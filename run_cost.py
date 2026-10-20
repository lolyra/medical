"""E7 — cost accounting.

(a) compile: from the results files already produced
      results.jsonl         fine-tuning throughput (img/s), FV encode and classifier times
      results_sweeps.jsonl  GMM fit seconds vs K and sample limit (E4, both regimes)
(b) bench (GPU): EfficientViT-B2 + native GAP head vs + Fisher-vector head at 224 and
      448 px: forward latency (ms/image, batch 1 and 16, fp32), peak GPU memory, params,
      FLOPs (fvcore for the backbone/head; the FV layer analytically: ~7 T K D),
      plus params/FLOPs of the other hybrid backbones used in E6b; and the cost of the
      Monte-Carlo KL estimate with 200k and 1M samples.
Outputs: results_cost.jsonl (one row per measurement) and cost_table.md.
"""
import argparse
import datetime
import json
import os
import statistics as st
import time
from collections import defaultdict

import numpy as np
import timm
import torch
from sklearn.mixture import GaussianMixture

from config import Config, add_arguments, code_version, config_from_args, seed_everything
from models import FisherLayer, FisherNet, count_params, create_backbone, load_backbone

TRAIN_SIZES = {'isic2018': 10015, 'covidct': 425}


def n_train(dataset):
    if dataset in TRAIN_SIZES:
        return TRAIN_SIZES[dataset]
    from medmnist import INFO
    return int(INFO[dataset]['n_samples']['train'])


def read_rows(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')


# --------------------------------------------------------------------------
def compile_tables(cfg, out_rows, md):
    e0 = [r for r in read_rows(os.path.join(cfg.results_dir, 'results.jsonl')) if r.get('seed') == 0]
    md.append('## Fine-tuning and Fisher-vector pipeline times (E0, seed 0, NVIDIA L4, fp32, batch 16)\n')
    md.append('| dataset | n_train | fine-tune s (20 ep) | img/s | GMM tokens | GMM fit s | FV encode s (train+val) | classifier s (20 ep) | test infer s (FV) |')
    md.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in sorted(e0, key=lambda r: r['dataset']):
        if r['head'] != 'fv' or not r.get('finetune_s'):
            continue
        nt = n_train(r['dataset'])
        ips = nt * 20 / r['finetune_s'] if r['finetune_s'] else float('nan')
        md.append(f"| {r['dataset']} | {nt} | {r['finetune_s']:.0f} | {ips:.0f} | {r.get('gmm_n_tokens')} | {r.get('gmm_fit_s', 0):.0f} | {r.get('fv_encode_s', 0):.0f} | {r.get('clf_train_s', 0):.0f} | {r.get('test_infer_s', 0):.1f} |")
        out_rows.append(dict(kind='e0_times', dataset=r['dataset'], n_train=nt, finetune_s=r['finetune_s'], img_per_s=ips,
                             gmm_n_tokens=r.get('gmm_n_tokens'), gmm_fit_s=r.get('gmm_fit_s'), fv_encode_s=r.get('fv_encode_s'),
                             clf_train_s=r.get('clf_train_s'), test_infer_s=r.get('test_infer_s')))
    sw = [r for r in read_rows(os.path.join(cfg.results_dir, 'results_sweeps.jsonl')) if r.get('experiment') == 'E4']
    for regime in ['B', 'A']:
        md.append(f'\n## GMM fit seconds vs K and sample limit (E4, regime {regime}, mean over datasets, 8 vCPU)\n')
        grid = defaultdict(list)
        for r in sw:
            if r.get('regime') == regime and r.get('gmm_fit_s') is not None:
                grid[(r['K'], str(r['n_label']))].append(r['gmm_fit_s'])
        ks = sorted({k for k, _ in grid}); ns = ['250', '500', '1000', '2000', '5000', '10000', 'all']
        md.append('| K | ' + ' | '.join(ns) + ' |')
        md.append('| --- |' + ' --- |' * len(ns))
        for k in ks:
            cells = [f"{st.mean(grid[(k, n)]):.0f} (n={len(grid[(k, n)])})" if grid.get((k, n)) else '-' for n in ns]
            md.append(f'| {k} | ' + ' | '.join(cells) + ' |')
            out_rows.append(dict(kind='e4_gmm_time', regime=regime, K=k,
                                 gmm_fit_s={n: st.mean(grid[(k, n)]) for n in ns if grid.get((k, n))}))


# --------------------------------------------------------------------------
class FVForward(torch.nn.Module):
    """Backbone tokens -> Fisher vector -> classifier, as one module for benchmarking."""

    def __init__(self, fisher_net: FisherNet):
        super().__init__()
        self.m = fisher_net

    def forward(self, x):
        return self.m.net.head.classifier(self.m.fisher_vector(self.m.local_features(x)))


@torch.no_grad()
def latency(model, x, iters=30, warmup=10):
    for _ in range(warmup):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0 / x.shape[0]      # ms per image


def flops(model, x):
    try:
        from fvcore.nn import FlopCountAnalysis
        fca = FlopCountAnalysis(model, x)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        return float(fca.total()) / x.shape[0]
    except Exception as e:
        print('fvcore failed:', e, flush=True)
        return None


def bench(cfg, out_rows, md, sizes, gmm_dataset):
    device = cfg.device
    ds_info = dict(n_classes=2, n_channels=3, n_dims=2)
    # GAP model = EfficientViT-B2 with its native head
    gap = create_backbone(cfg, ds_info, pretrained=False).to(device).eval()
    # FV model = same backbone, FV layer from a real GMM (regime A, gmm_dataset), classifier re-shaped
    gcfg = Config(dataset=gmm_dataset, seed=0, image_size=cfg.image_size, kernels=cfg.kernels, max_samples=cfg.max_samples,
                  sampling=cfg.sampling, root_dir=cfg.root_dir, data_dir=cfg.data_dir, results_dir=cfg.results_dir)
    fisher = FisherLayer(np.load(gcfg.gmm_path))
    fvnet = FisherNet.__new__(FisherNet)
    torch.nn.Module.__init__(fvnet)
    fvnet.stages = 2
    fvnet.net = create_backbone(cfg, ds_info, pretrained=False)
    fvnet.fisher_vector = fisher
    in_shape = fisher.output_dim(192)
    fvnet.net.head.classifier[0] = torch.nn.Linear(in_shape, fvnet.net.head.classifier[0].out_features, bias=False)
    fv = FVForward(fvnet).to(device).eval()
    md.append('\n## Inference cost, EfficientViT-B2 (fp32, NVIDIA L4): native GAP head vs Fisher-vector head\n')
    md.append('| input px | head | params (M) | GFLOPs/img | tokens T | ms/img (batch 1) | ms/img (batch 16) | peak GPU MB (batch 16) |')
    md.append('| --- | --- | --- | --- | --- | --- | --- | --- |')
    K, D = fisher.gmm.n_components, 192
    for s in sizes:
        for name, model in [('gap', gap), ('fv', fv)]:
            x1 = torch.randn(1, 3, s, s, device=device)
            x16 = torch.randn(16, 3, s, s, device=device)
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            ms1 = latency(model, x1)
            ms16 = latency(model, x16)
            peak = float(torch.cuda.max_memory_allocated() / 2 ** 20) if device == 'cuda' else None
            T = int(fvnet.local_features(x1).shape[1]) if name == 'fv' else None
            fl = flops(model, x1)
            if name == 'fv' and fl is not None:
                fl += 7.0 * T * K * D          # FV layer: posteriors + first/second-order statistics
            params = count_params(model) / 1e6
            md.append(f"| {s} | {name} | {params:.1f} | {fl / 1e9 if fl else float('nan'):.2f} | {T if T else '-'} | {ms1:.2f} | {ms16:.2f} | {peak if peak is None else round(peak)} |")
            out_rows.append(dict(kind='bench', model=cfg.model, head=name, input_size=s, params=count_params(model),
                                 flops=fl, tokens=T, ms_per_img_b1=ms1, ms_per_img_b16=ms16, peak_gpu_mem_mb=peak,
                                 fv_dim=in_shape if name == 'fv' else None))
    # other backbones (E6b): params / FLOPs of the frozen feature extractor at 224
    md.append('\n## Other hybrid backbones (frozen feature extractors, 224 px, 3 channels)\n')
    md.append('| backbone | params (M) | GFLOPs/img | last-two-stage widths | FV dim (K=16) |')
    md.append('| --- | --- | --- | --- | --- |')
    for name in ['efficientvit_b2', 'efficientformer_l1.snap_dist_in1k', 'maxvit_tiny_tf_224.in1k']:
        try:
            if name == 'efficientvit_b2':
                m = timm.create_model(name, pretrained=False, num_classes=0).to(device).eval()
                widths = [192, 384]
            else:
                m = timm.create_model(name, pretrained=False, features_only=True, out_indices=(-2, -1)).to(device).eval()
                widths = list(m.feature_info.channels())
            x = torch.randn(1, 3, 224, 224, device=device)
            fl = flops(m, x)
            d = int(np.gcd(widths[0], widths[1]))
            md.append(f"| {name} | {count_params(m) / 1e6:.1f} | {fl / 1e9 if fl else float('nan'):.2f} | {widths} | {(2 * d + 1) * 16} |")
            out_rows.append(dict(kind='backbone', model=name, params=count_params(m), flops=fl, widths=widths, fv_dim=(2 * d + 1) * 16))
        except Exception as e:
            print(name, 'failed:', e, flush=True)
    # MC-KL cost
    try:
        bcfg_path = os.path.join(cfg.root_dir, '..', 'features', f'{cfg.model}_s{cfg.image_size}', gmm_dataset, 'B', f'gmm_K{cfg.kernels}_n{cfg.max_samples}_{cfg.sampling}.npz')
        g1 = FisherLayer(np.load(gcfg.gmm_path)).gmm
        g2 = FisherLayer(np.load(os.path.normpath(bcfg_path))).gmm
        md.append('\n## Monte-Carlo KL divergence between two 192-d, K=16 GMMs (CPU, 8 vCPU)\n')
        md.append('| samples | seconds |')
        md.append('| --- | --- |')
        for n in [200_000, 1_000_000]:
            t0 = time.perf_counter()
            xs, _ = g1.sample(n)
            kl = float(np.mean(g1.score_samples(xs) - g2.score_samples(xs)))
            dt = time.perf_counter() - t0
            md.append(f'| {n} | {dt:.1f} |')
            out_rows.append(dict(kind='mc_kl', samples=n, seconds=dt, kl=kl))
    except Exception as e:
        print('MC-KL timing skipped:', e, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--sizes', nargs='*', type=int, default=[224, 448])
    parser.add_argument('--no-bench', action='store_true')
    parser.add_argument('--gmm-dataset', default='breastmnist')
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(0)
    out_path = os.path.join(cfg.results_dir, 'results_cost.jsonl')
    md = [f'# Cost accounting (E7), generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}, code {code_version()}\n']
    rows = []
    compile_tables(cfg, rows, md)
    if not args.no_bench:
        bench(cfg, rows, md, args.sizes, args.gmm_dataset)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    for r in rows:
        r['timestamp'] = stamp
        append(out_path, r)
    with open(os.path.join(cfg.results_dir, 'cost_table.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
