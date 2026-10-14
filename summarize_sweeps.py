#!/usr/bin/env python3
"""Summary of the GMM / Fisher-vector sweeps (stdlib only).

usage: python3 summarize_sweeps.py results_sweeps.jsonl [--regime A|B] [--metric auc]

Per regime:
  E4  K x n matrices of mean test AUC, mean GMM fit seconds and mean KL to the
      full-data GMM (over datasets); per K the smallest n whose mean AUC is within
      0.005 of the best n for that K.
  E5  sampling strategy x n: mean AUC, mean std over GMM seeds, mean KL.
  E5b Spearman rho of image entropy vs token statistics, per dataset.
  E8  fusion variants: descriptor dim, mean AUC / macro-F1, GMM seconds, Wilcoxon p vs gcd_split.
"""
import json
import sys
from collections import defaultdict

import itertools
import math


def wilcoxon(x, y):
    """Two-sided paired Wilcoxon signed-rank p-value; ties/zeros dropped."""
    d = [a - b for a, b in zip(x, y) if a != b]
    n = len(d)
    if n == 0:
        return float('nan')
    absd = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[absd[j + 1]]) == abs(d[absd[i]]):
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absd[k]] = r
        i = j + 1
    w_plus = sum(r for r, v in zip(ranks, d) if v > 0)
    w_minus = sum(r for r, v in zip(ranks, d) if v < 0)
    w = min(w_plus, w_minus)
    if n <= 20:
        count = 0
        for signs in itertools.product([0, 1], repeat=n):
            s = sum(r for r, sg in zip(ranks, signs) if sg)
            if s <= w:
                count += 1
        p = 2 * count / 2 ** n
        return min(1.0, p)
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w - mean) / sd
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

N_ORDER = ['250', '500', '1000', '2000', '5000', '10000', 'all']
FUSION_ORDER = ['gcd_split', 'stage3_only', 'downsample_to_min', 'zero_pad_to_max', 'per_stage_gmm', 'channel_shuffle_split']
SAMPLING_ORDER = ['entropy_top', 'entropy_bottom', 'random', 'class_stratified_random']


def n_labels(rows):
    labels = {r['n_label'] for r in rows}
    nums = sorted(int(x) for x in labels if x != 'all')
    return [str(x) for x in nums] + (['all'] if 'all' in labels else [])


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float('nan')


def std(v):
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return 0.0
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def fmt(x, nd=3):
    return '   -  ' if x is None or x != x else f'{x:.{nd}f}'


def e4(rows, metric):
    rows = [r for r in rows if r['experiment'] == 'E4']
    if not rows:
        return
    datasets = sorted({r['dataset'] for r in rows})
    ks = sorted({r['K'] for r in rows})
    ns = n_labels(rows)
    print(f'--- E4: K x n (datasets: {", ".join(datasets)}) ---')
    # n='all' means the whole training set, whose size differs per dataset; requested n that
    # exceed a dataset's training size were folded into 'all' for that dataset.
    cell = defaultdict(list)
    for r in rows:
        cell[(r['K'], r['n_label'])].append(r)
    for title, key in [(f'mean test {metric}', metric), ('mean GMM fit seconds', 'gmm_fit_s'), ('mean KL to full-data GMM', 'kl_to_full')]:
        print(f'{title}:')
        print(f'{"K":>4s} ' + ' '.join(f'{n:>8s}' for n in ns) + '   n_datasets')
        for K in ks:
            vals = [mean([r[key] for r in cell[(K, n)]]) if cell[(K, n)] else None for n in ns]
            counts = [len(cell[(K, n)]) for n in ns]
            nd = 1 if key == 'gmm_fit_s' else 3
            print(f'{K:>4d} ' + ' '.join(f'{fmt(v, nd):>8s}' for v in vals) + '   ' + '/'.join(str(c) for c in counts))
    print('smallest n within 0.005 of the best mean AUC for each K (datasets-average):')
    for K in ks:
        vals = {n: mean([r[metric] for r in cell[(K, n)]]) for n in ns if cell[(K, n)]}
        if not vals:
            continue
        best = max(vals.values())
        pick = next(n for n in ns if n in vals and vals[n] >= best - 0.005)
        print(f'  K={K:<3d} best n={max(vals, key=vals.get)} ({best:.3f}); smallest n within 0.005: {pick} ({vals[pick]:.3f})')
    # per-dataset best K at the paper's n
    print('per-dataset AUC at n=5000/all by K:')
    for d in datasets:
        line = []
        for K in ks:
            rs = [r for r in rows if r['dataset'] == d and r['K'] == K and r['n_label'] in ('5000', 'all')]
            rs = [r for r in rs if r['n_label'] == '5000'] or rs
            line.append(fmt(mean([r[metric] for r in rs])))
        print(f'  {d:16s} ' + ' '.join(f'K{K}={v}' for K, v in zip(ks, line)))


def e5(rows, metric):
    rows = [r for r in rows if r['experiment'] == 'E5']
    if not rows:
        return
    datasets = sorted({r['dataset'] for r in rows})
    ns = n_labels(rows)
    print(f'--- E5: sampling strategy x n at K=16 (datasets: {", ".join(datasets)}) ---')
    print(f'{"strategy":26s} ' + ' '.join(f'{"n=" + n:>26s}' for n in ns))
    print(f'{"":26s} ' + ' '.join(f'{"AUC  sd(gmm seeds)  KL":>26s}' for _ in ns))
    for s in [s for s in SAMPLING_ORDER if any(r['sampling'] == s for r in rows)]:
        parts = []
        for n in ns:
            per_ds = defaultdict(list)
            for r in rows:
                if r['sampling'] == s and r['n_label'] == n:
                    per_ds[r['dataset']].append(r)
            if not per_ds:
                parts.append(f'{"-":>26s}')
                continue
            auc = mean([mean([r[metric] for r in v]) for v in per_ds.values()])
            sd = mean([std([r[metric] for r in v]) for v in per_ds.values()])
            kl = mean([mean([r['kl_to_full'] for r in v]) for v in per_ds.values()])
            parts.append(f'{fmt(auc):>8s} {fmt(sd):>8s} {fmt(kl, 2):>8s}')
        print(f'{s:26s} ' + ' '.join(parts))
    # paired test entropy_top vs random at each n, over datasets
    for n in ns:
        a, b = [], []
        for d in datasets:
            x = [r[metric] for r in rows if r['dataset'] == d and r['sampling'] == 'entropy_top' and r['n_label'] == n]
            y = [r[metric] for r in rows if r['dataset'] == d and r['sampling'] == 'random' and r['n_label'] == n]
            if x and y:
                a.append(mean(x)); b.append(mean(y))
        if len(a) >= 2:
            print(f'  n={n}: entropy_top vs random: mean diff {mean(a) - mean(b):+.4f}, Wilcoxon p = {wilcoxon(a, b):.3f} (n={len(a)})')


def e5b(rows):
    rows = [r for r in rows if r['experiment'] == 'E5b']
    if not rows:
        return
    print('--- E5b: Spearman rho of image entropy vs token statistics (training set) ---')
    print(f'{"dataset":16s} {"cov trace":>10s} {"mean loglik":>12s} {"active comps":>13s}   n')
    for r in sorted(rows, key=lambda r: r['dataset']):
        c = r['correlations']
        print(f'{r["dataset"]:16s} {c["cov_trace"]["spearman_rho"]:>10.3f} {c["mean_loglik"]["spearman_rho"]:>12.3f} '
              f'{c["n_active_components"]["spearman_rho"]:>13.3f}   {r["n_train"]}')
    for k in ['cov_trace', 'mean_loglik', 'n_active_components']:
        print(f'  mean rho {k}: {mean([r["correlations"][k]["spearman_rho"] for r in rows]):.3f}')


def e8(rows, metric):
    rows = [r for r in rows if r['experiment'] == 'E8']
    if not rows:
        return
    datasets = sorted({r['dataset'] for r in rows})
    print(f'--- E8: fusion variants at K=16, n=5000, entropy_top (datasets: {", ".join(datasets)}) ---')
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r['fusion']][r['dataset']].append(r)
    fusions = [f for f in FUSION_ORDER if f in per]
    ref = {d: mean([r[metric] for r in per['gcd_split'][d]]) for d in per.get('gcd_split', {})}
    print(f'{"fusion":24s} {"dim":>6s} {"AUC":>7s} {"macroF1":>8s} {"GMM s":>7s} {"enc s":>7s} {"wins":>6s} {"p vs gcd":>9s}')
    for f in fusions:
        ds = sorted(per[f])
        auc = mean([mean([r[metric] for r in per[f][d]]) for d in ds])
        f1 = mean([mean([r['macro_f1'] for r in per[f][d]]) for d in ds])
        gs = mean([mean([r['gmm_fit_s'] for r in per[f][d]]) for d in ds])
        es = mean([mean([r['fv_encode_s'] for r in per[f][d]]) for d in ds])
        dim = per[f][ds[0]][0]['descriptor_dim']
        common = [d for d in ds if d in ref]
        a = [mean([r[metric] for r in per[f][d]]) for d in common]
        b = [ref[d] for d in common]
        wins = sum(x > y for x, y in zip(a, b))
        p = wilcoxon(a, b) if f != 'gcd_split' and len(common) >= 2 else float('nan')
        print(f'{f:24s} {dim:>6d} {auc:>7.3f} {f1:>8.3f} {gs:>7.1f} {es:>7.1f} {wins:>3d}/{len(common):<2d} {fmt(p):>9s}')


def main():
    path = sys.argv[1]
    metric = sys.argv[sys.argv.index('--metric') + 1] if '--metric' in sys.argv else 'auc'
    regimes = [sys.argv[sys.argv.index('--regime') + 1]] if '--regime' in sys.argv else ['B', 'A']
    rows = [json.loads(l) for l in open(path) if l.strip()]
    names = {'A': 'fine-tuned backbone (regime A)', 'B': 'ImageNet-pretrained frozen backbone (regime B)'}
    for reg in regimes:
        sub = [r for r in rows if r['regime'] == reg]
        if not sub:
            continue
        print(f'\n=== {names[reg]}: {len(sub)} rows ===')
        e4(sub, metric)
        e5(sub, metric)
        e5b(sub)
        e8(sub, metric)


if __name__ == '__main__':
    main()
