"""E6a — transformer-component ablation inside EfficientViT-B2 (one dataset, one regime).

For every token set (see backbones.TOKEN_SETS) the frozen backbone is run once,
a GMM (K, n, entropy sampling as in the paper) is fitted on the GCD-split tokens
of that set, and two training-free descriptors are cached per image:
  fv   improved Fisher vector of the set's split tokens
  gap  per-stage GAP of the set's stages, concatenated
Each descriptor then feeds the uniform classifier of the heads ablation
(lr x wd grid on validation with classifier seed 0, then seeds 1 and 2).
The paper's default set ``attn_only`` (stages[2]+stages[3]) is taken from
results_heads.jsonl (head 'fv' and 'gap_ms', selected rows) instead of being
recomputed; if those rows are missing it is computed here like the others.

GMM training tokens are capped at ``--max-gmm-tokens`` (default 8e6) by uniform
per-image token subsampling (seeded); this only triggers for 3D volumes and the
48-d conv_s01 set.  conv_s01 is skipped on 3D datasets (stage-0 volumes have
~44k tokens per image).

Rows -> results_e6.jsonl with experiment='E6a', token_set, head, regime, ...
"""
import argparse
import datetime
import json
import os
import time

import numpy as np
import timm
import torch
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

from backbones import TOKEN_SETS, backbone_tokens_model, gcd_split_concat
from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset, load_gmm_subset
from engine import metrics
from features import feature_dir
from heads import HeadModel
from models import FisherLayer
from run_heads import GRID_FULL, DescriptorBatches, predict, train_head

HEADS = ['fv', 'gap']
DEFAULT_SETS = ['conv_s1', 'conv_s01', 'all_stages']


def results_path(cfg):
    return os.path.join(cfg.results_dir, 'results_e6.jsonl')


def read_rows(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def append_row(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')


def find_row(rows, key):
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            return r
    return None


def mark_selected(path, key):
    rows = read_rows(path)
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            r['selected'] = True
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    os.replace(tmp, path)


# --------------------------------------------------------------------------
def set_dir(cfg, regime, token_set):
    return os.path.join(feature_dir(cfg, regime), f'e6a_{token_set}')


def per_image_cap(n_tokens_per_image, n_images, max_tokens):
    cap = max(1, max_tokens // max(1, n_images))
    return min(n_tokens_per_image, cap)


def subsample_tokens(x, cap, rng):
    """x (N, T, d) -> (N, min(T, cap), d) with a shared random token subset."""
    T = x.shape[1]
    if T <= cap:
        return x
    idx = np.sort(rng.choice(T, size=cap, replace=False))
    return x[:, idx]


def build_caches(cfg, ds_info, ds_data, regime, token_sets, max_gmm_tokens):
    """Fit the GMM and cache fv/gap descriptors for every token set in one extraction pass."""
    todo = [s for s in token_sets if not os.path.exists(os.path.join(set_dir(cfg, regime, s), 'done.json'))]
    if not todo:
        return {s: json.load(open(os.path.join(set_dir(cfg, regime, s), 'done.json'))) for s in token_sets}
    indices = sorted({i for s in todo for i in TOKEN_SETS[s]})
    extractor = backbone_tokens_model(cfg, ds_info, regime, indices=indices).to(cfg.device)
    pos = {i: k for k, i in enumerate(indices)}

    def set_tokens(stage_tokens, s):
        return [stage_tokens[pos[i]] for i in TOKEN_SETS[s]]

    # ---- 1. GMM per token set on the entropy-sampled subset -----------------
    subset, sub_info = load_gmm_subset(cfg)
    n_images = int(sub_info['n_gmm_samples'])
    rng = np.random.default_rng(cfg.seed)
    gmm_tokens = {s: [] for s in todo}
    caps = {}
    t0 = time.perf_counter()
    for inputs, _ in tqdm(subset, desc=f'e6a-gmm-{regime}', ascii=' >=', mininterval=5, leave=False):
        st = extractor(inputs.to(cfg.device, non_blocking=True))
        for s in todo:
            x, d = gcd_split_concat(set_tokens(st, s))
            if s not in caps:
                caps[s] = per_image_cap(x.shape[1], n_images, max_gmm_tokens)
            x = subsample_tokens(x.cpu().numpy(), caps[s], rng)
            gmm_tokens[s].append(x.reshape(-1, x.shape[-1]).astype(np.float32))
    extract_s = time.perf_counter() - t0
    gmm_meta, fishers = {}, {}
    for s in todo:
        x = np.concatenate(gmm_tokens[s], 0)
        gmm_tokens[s] = None
        print(f'[{regime}/{s}] GMM training tokens: {x.shape} (cap/image {caps[s]})', flush=True)
        t0 = time.perf_counter()
        gmm = GaussianMixture(n_components=cfg.kernels, covariance_type='diag', random_state=cfg.seed,
                              reg_covar=1e-4 * x.std(axis=1).max()).fit(x)
        gmm_s = time.perf_counter() - t0
        params = gmm._get_parameters()
        os.makedirs(set_dir(cfg, regime, s), exist_ok=True)
        gpath = os.path.join(set_dir(cfg, regime, s), f'gmm_K{cfg.kernels}_n{cfg.max_samples}_{cfg.sampling}.npz')
        np.savez_compressed(gpath, weights=params[0], means=params[1], covars=params[2], precision=params[3])
        gmm_meta[s] = dict(gmm_fit_s=gmm_s, gmm_n_tokens=int(x.shape[0]), gmm_dim=int(x.shape[1]),
                           gmm_n_images=n_images, tokens_per_image_cap=int(caps[s]),
                           gmm_converged=bool(gmm.converged_), gmm_iters=int(gmm.n_iter_),
                           subset_extract_s=extract_s, gmm_path=gpath)
        fishers[s] = FisherLayer(np.load(gpath)).to(cfg.device)
        del x

    # ---- 2. descriptors for every split --------------------------------------
    t0 = time.perf_counter()
    shapes = {s: {} for s in todo}
    for split in ['train', 'val', 'test']:
        acc = {s: dict(fv=[], gap=[]) for s in todo}
        ys = []
        for inputs, targets in tqdm(ds_data[split], desc=f'e6a-{regime}-{split}', ascii=' >=', mininterval=5, leave=False):
            st = extractor(inputs.to(cfg.device, non_blocking=True))
            for s in todo:
                toks = set_tokens(st, s)
                x, d = gcd_split_concat(toks)
                acc[s]['fv'].append(fishers[s](x).float().cpu())
                acc[s]['gap'].append(torch.cat([t.mean(1) for t in toks], 1).float().cpu())
                shapes[s][split] = dict(n_tokens=int(x.shape[1]), d=int(d), stage_dims=[int(t.shape[2]) for t in toks],
                                        stage_tokens=[int(t.shape[1]) for t in toks])
            ys.append(targets)
        y = torch.cat(ys, 0).numpy()
        for s in todo:
            arr = {k: torch.cat(v, 0).numpy().astype(np.float32) for k, v in acc[s].items()}
            arr['y'] = y
            np.savez(os.path.join(set_dir(cfg, regime, s), f'{split}_pooled.npz'), **arr)
    for s in todo:
        info = dict(regime=regime, token_set=s, stages=TOKEN_SETS[s], shapes=shapes[s],
                    descriptor_extract_s=time.perf_counter() - t0, gmm_meta=gmm_meta[s],
                    peak_gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if cfg.device == 'cuda' else None)
        with open(os.path.join(set_dir(cfg, regime, s), 'done.json'), 'w') as f:
            json.dump(info, f, indent=1)
    del extractor, fishers
    if cfg.device == 'cuda':
        torch.cuda.empty_cache()
    return {s: json.load(open(os.path.join(set_dir(cfg, regime, s), 'done.json'))) for s in token_sets}


def copy_attn_only_rows(cfg, regime, out_path):
    """Reuse the heads-ablation rows (fv, gap_ms) as the attn_only token set."""
    src = os.path.join(cfg.results_dir, 'results_heads.jsonl')
    rows = [r for r in read_rows(src)
            if r.get('dataset') == cfg.dataset and r.get('regime') == regime and r.get('selected')
            and r.get('head') in ('fv', 'gap_ms') and r.get('model', 'efficientvit_b2') == cfg.model
            and r.get('image_size') == cfg.image_size]
    if not rows:
        return False
    existing = read_rows(out_path)
    n = 0
    for r in rows:
        row = dict(r)
        row.update(experiment='E6a', token_set='attn_only', head='fv' if r['head'] == 'fv' else 'gap',
                   source='results_heads', stage_indices=TOKEN_SETS['attn_only'])
        key = dict(experiment='E6a', dataset=cfg.dataset, regime=regime, token_set='attn_only',
                   head=row['head'], clf_seed=row['clf_seed'], lr=row['lr'], wd=row['wd'])
        if find_row(existing, key) is None:
            append_row(out_path, row)
            n += 1
    print(f'attn_only: {n} rows copied from results_heads.jsonl', flush=True)
    return True


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--regime', required=True, choices=['A', 'B'])
    parser.add_argument('--token-sets', nargs='*', default=None)
    parser.add_argument('--grid', type=str, default=None)
    parser.add_argument('--extra-seeds', nargs='*', type=int, default=None)
    parser.add_argument('--head-epochs', type=int, default=20)
    parser.add_argument('--extract-batch', type=int, default=32)
    parser.add_argument('--max-gmm-tokens', type=int, default=8_000_000)
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.batch_size = args.extract_batch
    seed_everything(cfg.seed)
    regime = args.regime
    out_path = results_path(cfg)
    token_sets = args.token_sets or list(DEFAULT_SETS)
    grid = ([(float(a), float(b)) for a, b in (g.split(':') for g in args.grid.split(','))]
            if args.grid else GRID_FULL)
    extra_seeds = args.extra_seeds if args.extra_seeds is not None else [1, 2]
    epochs = args.head_epochs
    device = cfg.device

    ds_data, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    if ds_info['n_dims'] == 3 and 'conv_s01' in token_sets:
        token_sets = [s for s in token_sets if s != 'conv_s01']
        print('conv_s01 skipped on a 3D dataset', flush=True)
    if 'attn_only' not in token_sets and not copy_attn_only_rows(cfg, regime, out_path):
        token_sets = token_sets + ['attn_only']
        print('attn_only rows not found in results_heads.jsonl: computing them here', flush=True)
    print('CONFIG ' + json.dumps(dict(cfg.as_dict(), regime=regime, token_sets=token_sets, grid=grid,
                                      extra_seeds=extra_seeds, head_epochs=epochs)), flush=True)

    infos = build_caches(cfg, ds_info, ds_data, regime, token_sets, args.max_gmm_tokens)
    del ds_data

    for s in token_sets:
        pooled = {sp: np.load(os.path.join(set_dir(cfg, regime, s), f'{sp}_pooled.npz')) for sp in ['train', 'val', 'test']}
        ys = {sp: torch.from_numpy(pooled[sp]['y']) for sp in pooled}
        n_train = int(len(ys['train']))
        bs = int(min(256, max(16, n_train // 32)))
        info = infos[s]

        def batches(head, sp, shuffle, seed):
            return DescriptorBatches(torch.from_numpy(pooled[sp][head]), ys[sp], bs, shuffle, seed)

        def run_one(head, lr, wd, clf_seed, selected):
            key = dict(experiment='E6a', dataset=cfg.dataset, regime=regime, token_set=s, head=head,
                       lr=lr, wd=wd, clf_seed=clf_seed, image_size=cfg.image_size, kernels=cfg.kernels,
                       max_samples=cfg.max_samples, sampling=cfg.sampling, backbone_seed=cfg.seed, model=cfg.model)
            found = find_row(read_rows(out_path), key)
            if found is not None:
                return found
            seed_everything(clf_seed)
            in_dim = int(pooled['train'][head].shape[1])
            model = HeadModel(head, ds_info['n_classes'], in_dim=in_dim).to(device)
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            b = dict(train=batches(head, 'train', True, clf_seed), val=batches(head, 'val', False, clf_seed))
            tr = train_head(model, b, task, epochs, lr, wd, device, f'{cfg.dataset}/{regime}/{s}/{head} lr={lr} wd={wd} s={clf_seed}')
            t0 = time.perf_counter()
            y_true, y_score = predict(model, batches(head, 'test', False, clf_seed), task, device)
            test = metrics(task, y_true, y_score)
            row = dict(key)
            row.update(dict(
                split='test', task=task, selected=selected, head_epochs=epochs, stage_indices=TOKEN_SETS[s],
                stage_dims=info['shapes']['train']['stage_dims'], stage_tokens=info['shapes']['train']['stage_tokens'],
                gcd_dim=info['shapes']['train']['d'], n_tokens=info['shapes']['train']['n_tokens'],
                descriptor_dim=in_dim, val_auc=tr['val']['auc'], val_acc=tr['val']['acc'],
                auc=test['auc'], acc=test['acc'], macro_f1=test['macro_f1'], balanced_acc=test['balanced_acc'],
                per_class_recall=test['per_class_recall'], batch_size=bs,
                train_s=tr['train_s'], best_epoch=tr['best_epoch'], test_infer_s=time.perf_counter() - t0,
                gmm_fit_s=info['gmm_meta'].get('gmm_fit_s'), gmm_n_tokens=info['gmm_meta'].get('gmm_n_tokens'),
                gmm_dim=info['gmm_meta'].get('gmm_dim'), tokens_per_image_cap=info['gmm_meta'].get('tokens_per_image_cap'),
                descriptor_extract_s=info.get('descriptor_extract_s'),
                peak_gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if device == 'cuda' else None,
                n_train=n_train, n_val=int(len(ys['val'])), n_test=int(len(ys['test'])),
                torch_version=torch.__version__, timm_version=timm.__version__, code_version=code_version(),
                device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            ))
            append_row(out_path, row)
            print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'regime', 'token_set', 'head', 'lr', 'wd', 'clf_seed', 'val_auc', 'auc', 'acc', 'macro_f1']}), flush=True)
            return row

        for head in HEADS:
            grid_rows = [run_one(head, lr, wd, 0, selected=(len(grid) == 1)) for lr, wd in grid]
            best = max(grid_rows, key=lambda r: r['val_auc'] + r['val_acc'])
            if len(grid) > 1 and not best.get('selected'):
                mark_selected(out_path, dict(experiment='E6a', dataset=cfg.dataset, regime=regime, token_set=s,
                                             head=head, lr=best['lr'], wd=best['wd'], clf_seed=0))
            print(f'SELECTED {cfg.dataset}/{regime}/{s}/{head}: lr={best["lr"]} wd={best["wd"]}', flush=True)
            for sd in extra_seeds:
                run_one(head, best['lr'], best['wd'], sd, selected=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
