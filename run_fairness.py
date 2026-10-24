"""Stratified (demographic) evaluation of the fine-tuned ISIC2018 models (GAP native head
and Fisher-vector head) by sex, age band and anatomical site, on the official ISIC 2018
test set and on the ISIC 2019 external set (isic2019ext, see external.py).

For every (seed, head, set) the per-image scores are computed once and cached with the
image ids under <results>/fairness_preds/.  Metadata (age_approx, sex, anatom_site_general)
is read from <metadata-dir>/ISIC2018_Task3_Test_metadata.csv (ISIC archive API export) and
<metadata-dir>/ISIC_2019_Training_Metadata.csv (official challenge file).

Rows -> results_fairness.jsonl: one per (set, seed, attribute, group) with, for each head,
macro one-vs-rest AUC, balanced accuracy and macro-F1 over the classes present in the group,
95 % percentile bootstrap intervals (resampling within the group), and the paired bootstrap
interval of the FV - GAP difference.  Groups with fewer than --min-group images are skipped.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import time

import numpy as np

AGE_BANDS = [('<40', 0, 40), ('40-59', 40, 60), ('>=60', 60, 1000)]
ATTRIBUTES = ['sex', 'age_band', 'site']
HEADS = ['gap', 'fv']


# ---------------------------------------------------------------- metadata
def age_band(v):
    if v in (None, '', 'None'):
        return 'unknown'
    a = float(v)
    for name, lo, hi in AGE_BANDS:
        if lo <= a < hi:
            return name
    return 'unknown'


def clean(v):
    v = (v or '').strip().lower()
    return v if v and v != 'none' else 'unknown'


def read_metadata(path, id_col):
    meta = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            meta[row[id_col]] = dict(sex=clean(row.get('sex')), age_band=age_band(row.get('age_approx')),
                                     site=clean(row.get('anatom_site_general')))
    return meta


# ---------------------------------------------------------------- fast metrics (numpy only)
def _rank_average(x):
    """Average ranks (1-based) with ties, as scipy.stats.rankdata(method='average')."""
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def binary_auc(y_bin, s):
    """Mann-Whitney AUC; equals sklearn.roc_auc_score for a binary target."""
    n_pos = int(y_bin.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = _rank_average(s)
    return (r[y_bin].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def group_metrics(y_true, y_score, n_classes):
    """Macro OvR AUC, balanced accuracy and macro-F1 over the classes present in y_true
    (AUC over the classes that have both positives and negatives).  Equal to the
    sklearn values when every class is present."""
    y_pred = np.argmax(y_score, axis=1)
    aucs, recs, f1s = [], [], []
    for c in range(n_classes):
        pos = y_true == c
        n_c = int(pos.sum())
        if n_c == 0:
            continue
        if n_c < len(y_true):
            aucs.append(binary_auc(pos, y_score[:, c]))
        tp = int((pos & (y_pred == c)).sum())
        fp = int((~pos & (y_pred == c)).sum())
        recs.append(tp / n_c)
        f1s.append(2 * tp / (2 * tp + fp + (n_c - tp)) if (2 * tp + fp + (n_c - tp)) > 0 else 0.0)
    return dict(auc=float(np.mean(aucs)) if aucs else np.nan, bacc=float(np.mean(recs)),
                macro_f1=float(np.mean(f1s)), acc=float((y_pred == y_true).mean()))


def bootstrap_group(y_true, scores, n_classes, n_boot, seed):
    """Percentile bootstrap (within the group) of auc/bacc/macro_f1 for each head in
    ``scores`` (dict head -> y_score) and of the paired fv - gap difference."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ['auc', 'bacc', 'macro_f1']
    samples = {h: {k: [] for k in keys} for h in scores}
    diffs = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        m = {h: group_metrics(yt, s[idx], n_classes) for h, s in scores.items()}
        for h in scores:
            for k in keys:
                samples[h][k].append(m[h][k])
        if 'fv' in m and 'gap' in m:
            for k in keys:
                diffs[k].append(m['fv'][k] - m['gap'][k])

    def ci(v):
        v = np.asarray(v, dtype=np.float64)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            return [None, None]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    out = {h: {k + '_ci': ci(samples[h][k]) for k in keys} for h in scores}
    out['diff'] = {k + '_ci': ci(diffs[k]) for k in keys} if diffs['auc'] else {}
    return out


# ---------------------------------------------------------------- prediction (torch, lazy)
def predict_set(cfg, ds_info, head, set_name, max_images):
    import torch
    from torch.utils.data import DataLoader, Subset
    from datasets import load_dataset
    from engine import predict
    from external import load_external
    from models import FisherNet, load_backbone

    if set_name == 'test':
        ds_data, _ = load_dataset(cfg, shuffle=False)
        loader = ds_data['test']
        task = ds_info['task']
    else:
        loader, info = load_external(cfg, set_name)
        task = info['task']
    items = loader.dataset.items
    ids = [name for name, _ in items]
    if max_images and len(items) > max_images:
        idx = np.random.default_rng(cfg.seed).choice(len(items), max_images, replace=False)
        idx = sorted(idx.tolist())
        loader = DataLoader(Subset(loader.dataset, idx), batch_size=cfg.batch_size, num_workers=cfg.num_workers)
        ids = [ids[i] for i in idx]
    model = (load_backbone(cfg, ds_info) if head == 'gap' else FisherNet(cfg, ds_info, load_classifier=True)).to(cfg.device).eval()
    with torch.no_grad():
        y_true, y_score = predict(model, loader, task, cfg)
    del model
    return np.asarray(ids), y_true.reshape(-1).astype(int), y_score.astype(np.float64)


def main():
    from config import add_arguments, code_version, config_from_args, seed_everything
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--seeds', type=str, default='0,1,2')
    parser.add_argument('--sets', type=str, default='test,isic2019ext')
    parser.add_argument('--metadata-dir', type=str, default=None, help='default <data_dir>/isic_metadata')
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--min-group', type=int, default=20)
    parser.add_argument('--max-images', type=int, default=None, help='evaluate a seeded subset (smoke tests)')
    parser.add_argument('--tag', type=str, default='', help='suffix for the output file (smoke tests)')
    args = parser.parse_args()
    cfg = config_from_args(args)
    if cfg.dataset != 'isic2018':
        raise SystemExit('demographic metadata is available for isic2018 only')
    meta_dir = args.metadata_dir or os.path.join(cfg.data_dir, 'isic_metadata')
    meta_files = {'test': ('ISIC2018_Task3_Test_metadata.csv', 'isic_id'),
                  'isic2019ext': ('ISIC_2019_Training_Metadata.csv', 'image')}
    # download_external.sh places the ISIC 2019 metadata next to the images; download_isic_metadata.py
    # places it, with the ISIC 2018 archive exports, under <data_dir>/isic_metadata/.
    alt_2019 = os.path.join(cfg.data_dir, 'isic2019', 'ISIC_2019_Training_Metadata.csv')
    if not os.path.exists(os.path.join(meta_dir, meta_files['isic2019ext'][0])) and os.path.exists(alt_2019):
        meta_files['isic2019ext'] = (os.path.relpath(alt_2019, meta_dir), 'image')
    out_path = os.path.join(cfg.results_dir, f'results_fairness{args.tag}.jsonl')
    pred_dir = os.path.join(cfg.results_dir, 'fairness_preds')
    os.makedirs(pred_dir, exist_ok=True)
    existing = []
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                existing.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    done = {(r['set'], r['seed'], r['attribute'], r['group']) for r in existing}

    _, ds_info = load_dataset(cfg, shuffle=False)
    n_classes = ds_info['n_classes']
    sets = [s for s in args.sets.split(',') if s]
    seeds = [int(s) for s in args.seeds.split(',') if s]

    for seed in seeds:
        cfg.seed = seed
        seed_everything(seed)
        if not os.path.exists(cfg.backbone_path) or not os.path.exists(cfg.classifier_path):
            print(f'SKIP seed {seed}: missing {cfg.backbone_path} or {cfg.classifier_path}', flush=True)
            continue
        for set_name in sets:
            fname, id_col = meta_files[set_name]
            meta = read_metadata(os.path.join(meta_dir, fname), id_col)
            scores, ids, y_true = {}, None, None
            for head in HEADS:
                cache = os.path.join(pred_dir, f'{cfg.dataset}_{set_name}_seed{seed}_{head}{args.tag}.npz')
                if os.path.exists(cache) and not args.max_images:
                    z = np.load(cache, allow_pickle=False)
                    h_ids, h_true, h_score = z['ids'], z['y_true'], z['y_score']
                else:
                    t0 = time.perf_counter()
                    h_ids, h_true, h_score = predict_set(cfg, ds_info, head, set_name, args.max_images)
                    np.savez_compressed(cache, ids=h_ids, y_true=h_true, y_score=h_score)
                    print(f'PRED set={set_name} seed={seed} head={head} n={len(h_ids)} {time.perf_counter() - t0:.0f}s', flush=True)
                if ids is None:
                    ids, y_true = h_ids, h_true
                elif not (np.array_equal(ids, h_ids) and np.array_equal(y_true, h_true)):
                    raise SystemExit(f'prediction order mismatch between heads for {set_name} seed {seed}')
                scores[head] = h_score
            whole = {h: group_metrics(y_true, s, n_classes) for h, s in scores.items()}
            print('WHOLE ' + json.dumps(dict(set=set_name, seed=seed, n=int(len(ids)),
                                             **{f'{h}_{k}': round(v, 4) for h, m in whole.items() for k, v in m.items()})), flush=True)
            missing = [i for i in ids if i not in meta]
            if missing:
                print(f'WARN {len(missing)} images of {set_name} without metadata row (treated as unknown), e.g. {missing[:3]}', flush=True)
            attrs = {a: np.array([meta.get(i, {}).get(a, 'unknown') for i in ids]) for a in ATTRIBUTES}
            for attribute in ['all'] + ATTRIBUTES:
                groups = ['all'] if attribute == 'all' else sorted(set(attrs[attribute].tolist()))
                for group in groups:
                    if (set_name, seed, attribute, group) in done:
                        continue
                    mask = np.ones(len(ids), bool) if attribute == 'all' else attrs[attribute] == group
                    n = int(mask.sum())
                    if n < args.min_group:
                        print(f'SKIP group {attribute}={group} n={n} < {args.min_group}', flush=True)
                        continue
                    yt = y_true[mask]
                    sc = {h: s[mask] for h, s in scores.items()}
                    point = {h: group_metrics(yt, s, n_classes) for h, s in sc.items()}
                    bseed = int(hashlib.md5(f'{set_name}|{seed}|{attribute}|{group}'.encode()).hexdigest()[:8], 16)
                    t0 = time.perf_counter()
                    cis = bootstrap_group(yt, sc, n_classes, args.n_boot, bseed)
                    row = dict(dataset=cfg.dataset, set=set_name, seed=seed, attribute=attribute, group=group, n=n,
                               class_counts=np.bincount(yt, minlength=n_classes).tolist(),
                               image_size=cfg.image_size, stages=cfg.stages, kernels=cfg.kernels,
                               max_samples=cfg.max_samples, sampling=cfg.sampling, n_boot=args.n_boot)
                    for h in HEADS:
                        row.update({f'{h}_{k}': v for k, v in point[h].items()})
                        row.update({f'{h}_{k}': v for k, v in cis[h].items()})
                    row.update({f'diff_{k}': point['fv'][k] - point['gap'][k] for k in ['auc', 'bacc', 'macro_f1']})
                    row.update({f'diff_{k}': v for k, v in cis['diff'].items()})
                    row.update(dict(boot_s=time.perf_counter() - t0, code_version=code_version(),
                                    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
                    with open(out_path, 'a') as f:
                        f.write(json.dumps(row) + '\n')
                    print('RESULT ' + json.dumps(dict(set=set_name, seed=seed, attribute=attribute, group=group, n=n,
                                                      gap_auc=round(point['gap']['auc'], 4), fv_auc=round(point['fv']['auc'], 4),
                                                      diff_auc_ci=cis['diff'].get('auc_ci'),
                                                      gap_bacc=round(point['gap']['bacc'], 4), fv_bacc=round(point['fv']['bacc'], 4))), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
