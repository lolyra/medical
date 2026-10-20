#!/usr/bin/env python3
"""Summary of the pooling-head ablation (stdlib only).

usage: python3 summarize_heads.py results_heads.jsonl [--metric auc] [--regime A|B]

For each regime: mean over datasets of the test metrics per head (selected
configuration, mean over classifier seeds), win counts versus gap_s3, and a paired
Wilcoxon signed-rank test (exact for n <= 20, normal approximation above) of
fv vs gap_s3 and fv vs the best non-FV head.
"""
import itertools
import json
import math
import sys
from collections import defaultdict

HEAD_ORDER = ['gap_s3', 'gap_ms', 'gem_ms', 'gap_ms_proj', 'attn_ms', 'netvlad', 'fv', 'fv_gap']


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


def main():
    path = sys.argv[1]
    metric = 'auc'
    regimes = ['A', 'B']
    if '--metric' in sys.argv:
        metric = sys.argv[sys.argv.index('--metric') + 1]
    if '--regime' in sys.argv:
        regimes = [sys.argv[sys.argv.index('--regime') + 1]]
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r.get('selected')]
    # (regime, dataset, head) -> list of rows (one per clf seed)
    by = defaultdict(list)
    for r in rows:
        by[(r['regime'], r['dataset'], r['head'])].append(r)

    for regime in regimes:
        datasets = sorted({d for (rg, d, h) in by if rg == regime})
        heads = [h for h in HEAD_ORDER if any((regime, d, h) in by for d in datasets)]
        if not datasets:
            print(f'regime {regime}: no selected rows yet')
            continue
        # per dataset/head mean over seeds
        mean = {}
        for d in datasets:
            for h in heads:
                rs = by.get((regime, d, h))
                if rs:
                    mean[(d, h)] = {m: sum(r[m] for r in rs) / len(rs) for m in ['auc', 'acc', 'macro_f1', 'balanced_acc']}
                    mean[(d, h)]['n_seeds'] = len(rs)
        common = [d for d in datasets if all((d, h) in mean for h in heads)]
        title = {'A': 'fine-tuned backbone (regime A)', 'B': 'ImageNet-pretrained backbone, no fine-tuning (regime B)'}[regime]
        print(f'\n=== {title}: {len(datasets)} dataset(s), {len(common)} with all heads ===')
        print(f'{"dataset":16s} ' + ' '.join(f'{h:>11s}' for h in heads) + '   (test ' + metric + ', mean over seeds)')
        for d in datasets:
            cells = []
            for h in heads:
                m = mean.get((d, h))
                cells.append(f'{m[metric]:11.3f}' if m else f'{"-":>11s}')
            print(f'{d:16s} ' + ' '.join(cells))
        if common:
            print(f'{"MEAN":16s} ' + ' '.join(f'{sum(mean[(d, h)][metric] for d in common) / len(common):11.3f}' for h in heads))
            for m2 in ['acc', 'macro_f1']:
                print(f'{"mean " + m2:16s} ' + ' '.join(f'{sum(mean[(d, h)][m2] for d in common) / len(common):11.3f}' for h in heads))
            if 'gap_s3' in heads:
                print(f'{"wins vs gap_s3":16s} ' + ' '.join(
                    f'{sum(mean[(d, h)][metric] > mean[(d, "gap_s3")][metric] for d in common):6d}/{len(common):<4d}' for h in heads))
            if 'fv' in heads and 'gap_s3' in heads:
                fv = [mean[(d, 'fv')][metric] for d in common]
                gp = [mean[(d, 'gap_s3')][metric] for d in common]
                print(f'Wilcoxon fv vs gap_s3 ({metric}, n={len(common)}): p = {wilcoxon(fv, gp):.4f}  mean diff {sum(a - b for a, b in zip(fv, gp)) / len(common):+.4f}')
                others = [h for h in heads if h not in ('fv', 'fv_gap')]
                if others:
                    best_h = max(others, key=lambda h: sum(mean[(d, h)][metric] for d in common))
                    ob = [mean[(d, best_h)][metric] for d in common]
                    print(f'Wilcoxon fv vs best non-FV head ({best_h}): p = {wilcoxon(fv, ob):.4f}  mean diff {sum(a - b for a, b in zip(fv, ob)) / len(common):+.4f}')
                if 'fv_gap' in heads:
                    fg = [mean[(d, 'fv_gap')][metric] for d in common]
                    print(f'Wilcoxon fv_gap vs gap_s3: p = {wilcoxon(fg, gp):.4f}  mean diff {sum(a - b for a, b in zip(fg, gp)) / len(common):+.4f}')


if __name__ == '__main__':
    main()
