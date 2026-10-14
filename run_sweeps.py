"""GMM / Fisher-vector sweeps on the cached frozen-backbone tokens, for one (dataset, regime).

  E4   K x n sweep (entropy_top sampling, GCD split): GMM cost, KL to the full-data GMM,
       downstream metrics with the classifier configuration selected for the FV head in
       the pooling-head ablation (results_heads.jsonl), classifier seed 0.
  E5   sampling strategies at K = 16, n in {1000, 5000}, 3 GMM/sampling seeds, + E5b
       (image entropy vs token-set statistics, no training).
  E8   multi-stage fusion variants at K = 16, n = 5000, entropy_top, classifier seeds 0-2.

One JSON line per evaluated point in results_sweeps.jsonl; resumable (existing rows are skipped).
Regime A = seed-0 fine-tuned backbone, B = ImageNet-pretrained backbone (never fine-tuned).
"""
import argparse
import datetime
import json
import os
import time

import numpy as np
import timm
import torch

from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset
from engine import metrics
from features import extract_features, feature_dir, load_pooled, load_tokens
from heads import HeadModel
from run_heads import DescriptorBatches, predict, train_head
from sweeps import (FUSIONS, SAMPLINGS, encode_split, entropy_correlations, fit_fusion_gmms, fusion_dims,
                    kl_mc, load_params, save_params, select_images, train_entropies)

E4_K = [4, 8, 16, 32, 64]
E4_N = [250, 500, 1000, 2000, 5000, 10000, 'all']
E5_N = [1000, 5000]
E5_SEEDS = [0, 1, 2]
E8_CLF_SEEDS = [0, 1, 2]
KL_SAMPLES = 200_000
PAPER_K, PAPER_N = 16, 5000


# --------------------------------------------------------------------------
# results file
# --------------------------------------------------------------------------
def results_path(cfg):
    return os.path.join(cfg.results_dir, 'results_sweeps.jsonl')


def read_rows(cfg):
    rows = []
    if os.path.exists(results_path(cfg)):
        with open(results_path(cfg)) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def find_row(rows, key):
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            return r
    return None


def append_row(cfg, row):
    with open(results_path(cfg), 'a') as f:
        f.write(json.dumps(row) + '\n')


def selected_classifier_config(cfg, regime):
    """lr / wd chosen on validation for the FV head in the pooling-head ablation."""
    path = os.path.join(cfg.results_dir, 'results_heads.jsonl')
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (r.get('dataset') == cfg.dataset and r.get('regime') == regime and r.get('head') == 'fv'
                        and r.get('selected') and r.get('clf_seed') == 0):
                    return float(r['lr']), float(r['wd']), 'results_heads'
    return 1e-4, 0.0, 'default'


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--regime', required=True, choices=['A', 'B'])
    parser.add_argument('--experiment', required=True, choices=['E4', 'E5', 'E8'])
    parser.add_argument('--head-epochs', type=int, default=20)
    parser.add_argument('--k-values', nargs='*', type=int, default=None)
    parser.add_argument('--n-values', nargs='*', default=None, help='integers and/or "all"')
    parser.add_argument('--samplings', nargs='*', default=None)
    parser.add_argument('--fusions', nargs='*', default=None)
    parser.add_argument('--gmm-seeds', nargs='*', type=int, default=None)
    parser.add_argument('--clf-seeds', nargs='*', type=int, default=None)
    parser.add_argument('--kl-samples', type=int, default=KL_SAMPLES)
    parser.add_argument('--extract-batch', type=int, default=64)
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.batch_size = args.extract_batch
    seed_everything(cfg.seed)
    regime, exp, epochs, device = args.regime, args.experiment, args.head_epochs, cfg.device
    k_values = args.k_values or E4_K
    n_values = [v if v == 'all' else int(v) for v in (args.n_values or E4_N)]
    samplings = args.samplings or SAMPLINGS
    fusions = args.fusions or FUSIONS
    gmm_seeds = args.gmm_seeds if args.gmm_seeds is not None else E5_SEEDS
    clf_seeds = args.clf_seeds if args.clf_seeds is not None else E8_CLF_SEEDS
    lr, wd, lr_source = selected_classifier_config(cfg, regime)
    print('CONFIG ' + json.dumps(dict(cfg.as_dict(), regime=regime, experiment=exp, lr=lr, wd=wd, lr_source=lr_source,
                                      k_values=k_values, n_values=n_values, samplings=samplings, fusions=fusions,
                                      gmm_seeds=gmm_seeds, clf_seeds=clf_seeds, head_epochs=epochs)), flush=True)

    # ---- features (already cached on the VM; built here for smoke tests) -----
    ds_data, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    finfo = extract_features(cfg, ds_info, ds_data, regime, store_tokens=True)
    del ds_data
    fdir = feature_dir(cfg, regime)
    sweep_dir = os.path.join(fdir, 'sweeps')
    os.makedirs(sweep_dir, exist_ok=True)
    pooled = {s: load_pooled(cfg, regime, s) for s in ['train', 'val', 'test']}
    ys = {s: torch.from_numpy(pooled[s]['y']) for s in pooled}
    labels_train = pooled['train']['y']
    tokens = {s: load_tokens(cfg, regime, s, in_memory=True) for s in pooled}
    d3, d4 = int(finfo['shapes']['train']['s3'][1]), int(finfo['shapes']['train']['s4'][1])
    n_train = int(len(ys['train']))
    entropies = train_entropies(cfg, os.path.normpath(os.path.join(fdir, '..')))
    assert len(entropies) == n_train, (len(entropies), n_train)
    bs = int(min(256, max(16, n_train // 32)))
    rows = read_rows(cfg)

    def n_label_to_count(n):
        return n_train if n == 'all' else min(int(n), n_train)

    def effective_n_values():
        """Drop requested n that equal or exceed the training-set size (they coincide with 'all')."""
        out, seen = [], set()
        for n in n_values:
            c = n_label_to_count(n)
            if c in seen:
                continue
            seen.add(c)
            out.append('all' if c == n_train else n)
        return out

    # ---- GMM cache --------------------------------------------------------
    def gmm_file(fusion, K, sampling, n_label, gmm_seed):
        return os.path.join(sweep_dir, f'gmm_{fusion}_K{K}_{sampling}_n{n_label}_s{gmm_seed}.npz')

    def get_gmm(fusion, K, sampling, n_label, gmm_seed):
        path = gmm_file(fusion, K, sampling, n_label, gmm_seed)
        if os.path.exists(path):
            return load_params(path)
        idx = select_images(sampling, n_label_to_count(n_label), entropies, labels_train, gmm_seed)
        params, info = fit_fusion_gmms(fusion, tokens['train'][0], tokens['train'][1], idx, K, gmm_seed)
        print(f'[gmm] {fusion} K={K} {sampling} n={n_label} ({len(idx)} images, {info["gmm_n_tokens"]} tokens) '
              f'{info["gmm_fit_s"]:.1f}s iters={info["gmm_iters"]} converged={info["gmm_converged"]}', flush=True)
        save_params(path, params, info)
        return params, info

    def kl_to_full(params, K, fusion='gcd_split'):
        if fusion != 'gcd_split':
            return None, None
        full, _ = get_gmm(fusion, K, 'entropy_top', 'all', 0)
        return kl_mc(full[0], params[0], n_samples=args.kl_samples, seed=0)

    # ---- one evaluated point -------------------------------------------------
    def evaluate_point(experiment, fusion, K, sampling, n_label, gmm_seed, clf_seed, extra=None):
        key = dict(experiment=experiment, dataset=cfg.dataset, regime=regime, fusion=fusion, K=K,
                   sampling=sampling, n_label=str(n_label), gmm_seed=gmm_seed, clf_seed=clf_seed,
                   image_size=cfg.image_size, backbone_seed=cfg.seed, model=cfg.model)
        existing = find_row(rows, key)
        if existing is not None:
            return existing
        params, ginfo = get_gmm(fusion, K, sampling, n_label, gmm_seed)
        kl, kl_s = kl_to_full(params, K, fusion)
        feats = {}
        enc_s = 0.0
        for s in ['train', 'val', 'test']:
            feats[s], t = encode_split(fusion, params, tokens[s][0], tokens[s][1], device)
            enc_s += t
        seed_everything(clf_seed)
        model = HeadModel('fv', ds_info['n_classes'], in_dim=int(feats['train'].shape[1])).to(device)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        batches = dict(train=DescriptorBatches(feats['train'], ys['train'], bs, True, clf_seed),
                       val=DescriptorBatches(feats['val'], ys['val'], bs, False, clf_seed))
        info = train_head(model, batches, task, epochs, lr, wd, device,
                          f'{cfg.dataset}/{regime}/{experiment} {fusion} K={K} {sampling} n={n_label} g={gmm_seed} c={clf_seed}')
        t0 = time.perf_counter()
        y_true, y_score = predict(model, DescriptorBatches(feats['test'], ys['test'], bs, False, clf_seed), task, device)
        test = metrics(task, y_true, y_score)
        row = dict(key)
        row.update(dict(
            n_images=int(ginfo.get('n_gmm_images', n_label_to_count(n_label))), n_train=n_train,
            n_tokens=ginfo.get('gmm_n_tokens'), gmm_dim=ginfo.get('gmm_dim'), descriptor_dim=int(feats['train'].shape[1]),
            lr=lr, wd=wd, lr_source=lr_source, head_epochs=epochs, batch_size=bs, task=task,
            gmm_fit_s=ginfo.get('gmm_fit_s'), gmm_peak_rss_mb=ginfo.get('gmm_peak_rss_mb'),
            gmm_tokens_mb=ginfo.get('gmm_tokens_mb'), gmm_iters=ginfo.get('gmm_iters'),
            gmm_converged=ginfo.get('gmm_converged'),
            fv_encode_s=enc_s, clf_train_s=info['train_s'], best_epoch=info['best_epoch'],
            kl_to_full=kl, kl_mc_samples=args.kl_samples if kl is not None else None, kl_mc_s=kl_s,
            val_auc=info['val']['auc'], val_acc=info['val']['acc'],
            auc=test['auc'], acc=test['acc'], macro_f1=test['macro_f1'], balanced_acc=test['balanced_acc'],
            per_class_recall=test['per_class_recall'], test_infer_s=time.perf_counter() - t0,
            peak_gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if device == 'cuda' else None,
            torch_version=torch.__version__, timm_version=timm.__version__, code_version=code_version(),
            device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        ))
        if extra:
            row.update(extra)
        append_row(cfg, row)
        rows.append(row)
        print('RESULT ' + json.dumps({k: row[k] for k in ['experiment', 'dataset', 'regime', 'fusion', 'K', 'sampling',
                                                           'n_label', 'gmm_seed', 'clf_seed', 'auc', 'acc', 'kl_to_full', 'gmm_fit_s']}), flush=True)
        del model, feats
        return row

    # ---- experiments ---------------------------------------------------------
    if exp == 'E4':
        for K in k_values:
            for n in effective_n_values():
                evaluate_point('E4', 'gcd_split', K, 'entropy_top', n, 0, 0)

    elif exp == 'E5':
        for n in E5_N if args.n_values is None else [v for v in n_values if v != 'all']:
            n_eff = 'all' if n_label_to_count(n) == n_train else n
            for sampling in samplings:
                for g in gmm_seeds:
                    evaluate_point('E5', 'gcd_split', PAPER_K, sampling, n_eff, g, 0)
        # E5b: no training
        key = dict(experiment='E5b', dataset=cfg.dataset, regime=regime, fusion='gcd_split', K=PAPER_K,
                   sampling='entropy_top', n_label='all', gmm_seed=0, clf_seed=None,
                   image_size=cfg.image_size, backbone_seed=cfg.seed, model=cfg.model)
        if find_row(rows, key) is None:
            full, _ = get_gmm('gcd_split', PAPER_K, 'entropy_top', 'all', 0)
            t0 = time.perf_counter()
            corr = entropy_correlations(entropies, tokens['train'][0], tokens['train'][1], full[0])
            row = dict(key)
            row.update(dict(kind='entropy_corr', n_train=n_train, correlations=corr, compute_s=time.perf_counter() - t0,
                            code_version=code_version(),
                            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
            append_row(cfg, row)
            rows.append(row)
            print('RESULT E5b ' + json.dumps({k: round(v['spearman_rho'], 3) for k, v in corr.items() if 'spearman_rho' in v}), flush=True)

    elif exp == 'E8':
        n_eff = 'all' if n_label_to_count(PAPER_N) == n_train else PAPER_N
        for fusion in fusions:
            for c in clf_seeds:
                evaluate_point('E8', fusion, PAPER_K, 'entropy_top', n_eff, 0, c,
                               extra=dict(fusion_dims=fusion_dims(fusion, d3, d4)))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
