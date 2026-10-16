"""E12b — multi-resolution GMM follow-up to the robustness study (E12).

Question: is the Fisher-vector collapse under input-resolution change (and blur / noise)
a GMM-training-distribution effect that a dictionary fitted on tokens from several
resolutions removes?

Fine-tuned seed-0 backbone, paper recipe otherwise (2 stages, GCD split, K = 16,
entropy sampling of ``--max-samples`` images per resolution, no augmentation).
  1. training tokens are extracted at each of ``--resolutions`` (default 160/224/320 px,
     same preprocessing pipeline as run_robust.py's resolution rows), pooled (each
     resolution capped at ``--tokens-per-res`` tokens by a seeded uniform token sample);
  2. one diagonal GMM is fitted on the pool  -> <fv_dir>_multires/gmm.npz;
  3. two classifiers (same recipe as run_experiment.py, ``--clf-seeds`` seeds each):
       fv_multires_gmm             trained on 224-px Fisher vectors of the multi-res GMM
       fv_multires_gmm_multires_train  trained on the Fisher vectors of all resolutions mixed
  4. every E12 condition (clean, noise 0.05/0.1, blur 1.5, JPEG 30, contrast 0.5,
     downscale 112, input 160/224/320 px) is evaluated for both variants.
Rows -> results_robust.jsonl with ``variant``, ``gmm='multires'``, ``train``, ``clf_seed``.
The single-resolution control (head='fv') and the GAP reference (head='gap') are the
E12 rows already in that file (gmm/train absent = 'single224').
"""
import argparse
import copy
import datetime
import json
import os
import time

import numpy as np
import timm
import torch
from tqdm import tqdm

import datasets
from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset, load_gmm_subset
from engine import TensorBatches, encode_loader, evaluate, fit
from models import FisherLayer, FisherNet, count_params
from run_robust import CORRUPTIONS, RESOLUTIONS, Corruption, read_rows
from sweeps import fit_gmm_tokens

VARIANTS = {
    'fv_multires_gmm': 'single224',
    'fv_multires_gmm_multires_train': 'multires',
}


def with_size(cfg, size):
    c = copy.copy(cfg)
    c.image_size = size
    return c


def extract_tokens(cfg, ds_info, size):
    """Entropy-sampled training tokens at one input size: (n_tokens, d) float32."""
    subset, sub_info = load_gmm_subset(with_size(cfg, size))
    extractor = FisherNet(cfg, ds_info, features_only=True).eval().to(cfg.device)
    feats = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for inputs, _ in tqdm(subset, desc=f'extract@{size}', ascii=' >=', mininterval=5, leave=False):
            feats.append(extractor(inputs.to(cfg.device, non_blocking=True)).cpu())
    x = torch.cat(feats, 0).numpy()
    tokens_per_image = int(x.shape[1])
    x = x.reshape(-1, x.shape[-1])
    del extractor, feats
    return x, dict(size=size, n_images=int(sub_info['n_gmm_samples']), tokens_per_image=tokens_per_image,
                   n_tokens=int(x.shape[0]), extract_s=time.perf_counter() - t0)


def cap_tokens(x, cap, seed):
    if cap is None or x.shape[0] <= cap:
        return x
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(x.shape[0], size=cap, replace=False))
    return x[idx]


class MultiResFisherNet(FisherNet):
    """FisherNet whose Fisher layer uses the multi-resolution GMM."""

    def __init__(self, cfg, ds_info, params):
        super().__init__(cfg, ds_info)          # loads the backbone and the (unused) single GMM
        self.fisher_vector = FisherLayer(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--resolutions', type=int, nargs='+', default=RESOLUTIONS)
    parser.add_argument('--clf-seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--tokens-per-res', type=int, default=1_470_000,
                        help='cap on the number of tokens kept per resolution for the GMM fit')
    parser.add_argument('--only', nargs='*', default=None, help='subset of corruption names (plus "resolution")')
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.num_workers = 0                       # deterministic corruptions (single process)
    seed_everything(cfg.seed)
    print('CONFIG ' + json.dumps(cfg.as_dict()), flush=True)

    out_path = os.path.join(cfg.results_dir, 'results_robust.jsonl')
    mr_dir = cfg.fv_dir + '_multires'
    os.makedirs(mr_dir, exist_ok=True)
    gmm_path = os.path.join(mr_dir, 'gmm.npz')
    meta_path = os.path.join(mr_dir, 'gmm_meta.json')

    _, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    if ds_info['n_dims'] == 3:
        raise SystemExit('E12b runs on 2D datasets')
    if not os.path.exists(cfg.backbone_path):
        raise SystemExit(f'missing fine-tuned backbone {cfg.backbone_path}')

    # ---- 1-2. pooled multi-resolution tokens -> one GMM ---------------------
    if not os.path.exists(gmm_path):
        pools, infos = [], []
        for size in args.resolutions:
            x, info = extract_tokens(cfg, ds_info, size)
            x = cap_tokens(x, args.tokens_per_res, cfg.seed + size)
            info['n_tokens_kept'] = int(x.shape[0])
            pools.append(x)
            infos.append(info)
            print('TOKENS ' + json.dumps(info), flush=True)
        x = np.concatenate(pools, 0)
        del pools
        print(f'multi-res GMM training tokens: {x.shape}', flush=True)
        params, fit_info = fit_gmm_tokens(x, cfg.kernels, cfg.seed)
        np.savez_compressed(gmm_path, **params)
        with open(meta_path, 'w') as f:
            json.dump(dict(resolutions=args.resolutions, per_resolution=infos, **fit_info), f, indent=1)
        del x
    gmm_meta = json.load(open(meta_path))
    params = dict(np.load(gmm_path))

    model = MultiResFisherNet(cfg, ds_info, params).to(cfg.device).eval()
    head = model.head.to(cfg.device)

    # ---- 3. classifiers -------------------------------------------------------
    ds224, _ = load_dataset(cfg, shuffle=False)
    x_va, y_va = encode_loader(model, ds224['val'], cfg)
    train_sets = {}
    for variant, train_mode in VARIANTS.items():
        sizes = [cfg.image_size] if train_mode == 'single224' else list(args.resolutions)
        xs, ys = [], []
        for size in sizes:
            ds, _ = load_dataset(with_size(cfg, size), shuffle=False)
            x, y = encode_loader(model, ds['train'], cfg)
            xs.append(x)
            ys.append(y)
        train_sets[variant] = (torch.cat(xs, 0), torch.cat(ys, 0))
        print(f'{variant}: train FVs {tuple(train_sets[variant][0].shape)} from sizes {sizes}', flush=True)

    clf_paths = {}
    for variant in VARIANTS:
        x_tr, y_tr = train_sets[variant]
        for s in args.clf_seeds:
            path = os.path.join(mr_dir, f'classifier_{variant}_seed{s}.pth')
            clf_paths[(variant, s)] = path
            if os.path.exists(path):
                continue
            seed_everything(s)
            fresh = MultiResFisherNet(cfg, ds_info, params).head.to(cfg.device)   # freshly initialised head
            batches = dict(train=TensorBatches(x_tr, y_tr, cfg.batch_size, True, s),
                           val=TensorBatches(x_va, y_va, cfg.batch_size, False, s))
            info = fit(fresh, batches, task, cfg, cfg.clf_epochs, cfg.lr_clf, path, f'{variant}-s{s}')
            with open(path.replace('.pth', '_meta.json'), 'w') as f:
                json.dump(info, f, indent=1)
            del fresh
    del train_sets

    # ---- 4. evaluation under every E12 condition --------------------------------
    done = read_rows(out_path)
    conditions = [(n, l, cfg.image_size) for n, l in CORRUPTIONS if args.only is None or n in args.only]
    if args.only is None or 'resolution' in args.only:
        conditions += [('resolution', r, r) for r in RESOLUTIONS]

    def key_of(variant, s, name, level, size):
        return dict(dataset=cfg.dataset, seed=cfg.seed, clf_seed=s, head='fv', variant=variant,
                    gmm='multires', train=VARIANTS[variant], corruption=name, level=float(level),
                    image_size=cfg.image_size, input_size=size, stages=cfg.stages, kernels=cfg.kernels,
                    max_samples=cfg.max_samples)

    for name, level, size in conditions:
        todo = [(v, s) for v in VARIANTS for s in args.clf_seeds
                if not any(all(r.get(k) == val for k, val in key_of(v, s, name, level, size).items()) for r in done)]
        if not todo:
            continue
        datasets.CORRUPTION = Corruption(name, level) if name != 'resolution' else None
        ds, _ = load_dataset(with_size(cfg, size), shuffle=False)
        t0 = time.perf_counter()
        x_te, y_te = encode_loader(model, ds['test'], cfg)
        datasets.CORRUPTION = None
        encode_s = time.perf_counter() - t0
        for variant, s in todo:
            head.load_state_dict(torch.load(clf_paths[(variant, s)], map_location='cpu', weights_only=True))
            m = evaluate(head, TensorBatches(x_te, y_te, cfg.batch_size, False, s), task, cfg)
            m.pop('infer_s', None)
            row = key_of(variant, s, name, level, size)
            row.update(dict(split='test', task=task, n_test=len(ds['test'].dataset), eval_s=encode_s,
                            gmm_n_tokens=gmm_meta.get('gmm_n_tokens'), gmm_fit_s=gmm_meta.get('gmm_fit_s'),
                            gmm_resolutions=gmm_meta.get('resolutions'), n_params=count_params(model.net),
                            torch_version=torch.__version__, timm_version=timm.__version__,
                            code_version=code_version(),
                            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
            row.update(m)
            with open(out_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
            done.append(row)
            print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'variant', 'clf_seed', 'corruption', 'level', 'input_size', 'auc', 'acc', 'macro_f1']}), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
