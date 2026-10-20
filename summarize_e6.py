"""Summarise results_e6.jsonl (E6a transformer-component ablation, E6b other backbones)
and results_baselines.jsonl.  Stdlib only.

Usage: python3 -I summarize_e6.py results_e6.jsonl [results_baselines.jsonl]
"""
import json
import math
import sys
from collections import defaultdict

import itertools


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


HEADS8 = ['gap_s3', 'gap_ms', 'gem_ms', 'gap_ms_proj', 'attn_ms', 'netvlad', 'fv', 'fv_gap']
SETS = ['conv_s01', 'conv_s1', 'attn_only', 'all_stages']


def mean(v):
    return sum(v) / len(v) if v else float('nan')


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def per_dataset_means(rows, keys, metric='auc'):
    """selected rows -> {key tuple -> {dataset -> mean over clf seeds}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get('selected'):
            acc[tuple(r[k] for k in keys)][r['dataset']].append(r[metric])
    return {k: {d: mean(v) for d, v in dd.items()} for k, dd in acc.items()}


def e6a(rows):
    rows = [r for r in rows if r.get('experiment') == 'E6a']
    for regime in ['B', 'A']:
        rr = [r for r in rows if r['regime'] == regime]
        if not rr:
            continue
        by = per_dataset_means(rr, ['token_set', 'head'])
        datasets = sorted({d for v in by.values() for d in v})
        print(f'\n=== E6a transformer-component ablation, regime {regime} ({len(datasets)} datasets) ===')
        print('token_set     stages      d   dims(FV/GAP)   ' + ''.join(f'{h:>10s}' for h in ['fv', 'gap']) + '   FV-GAP    p(FV vs GAP)   n   FV vs attn_only FV: diff, p')
        attn = by.get(('attn_only', 'fv'), {})
        for s in SETS:
            if ('fv', ) and (s, 'fv') not in by:
                continue
            fvd, gpd = by[(s, 'fv')], by.get((s, 'gap'), {})
            common = sorted(set(fvd) & set(gpd))
            info = next((r for r in rr if r['token_set'] == s and r['head'] == 'fv'), {})
            dims = f"{info.get('descriptor_dim', '-')}/{next((r.get('descriptor_dim') for r in rr if r['token_set'] == s and r['head'] == 'gap'), '-')}"
            stg = info.get('stage_indices', info.get('stages', '-'))
            d = info.get('gcd_dim', '-')
            p = wilcoxon([fvd[k] for k in common], [gpd[k] for k in common]) if common else float('nan')
            common_a = sorted(set(fvd) & set(attn))
            da = mean([fvd[k] - attn[k] for k in common_a]) if common_a else float('nan')
            pa = wilcoxon([fvd[k] for k in common_a], [attn[k] for k in common_a]) if common_a else float('nan')
            print(f"{s:12s} {str(stg):>10s} {str(d):>4s} {dims:>14s}   {mean([fvd[k] for k in common]):10.3f}{mean([gpd[k] for k in common]):10.3f}   {mean([fvd[k] - gpd[k] for k in common]):+.3f}   {p:10.4f}  {len(common):3d}   {da:+.3f}, p={pa:.4f}")
        print('per-dataset FV AUC by token set:')
        print(f"{'dataset':16s}" + ''.join(f'{s:>12s}' for s in SETS))
        for ds in datasets:
            print(f'{ds:16s}' + ''.join(f"{by.get((s, 'fv'), {}).get(ds, float('nan')):12.3f}" for s in SETS))


def e6b(rows):
    rows = [r for r in rows if r.get('experiment') == 'E6b']
    if not rows:
        return
    for bb in sorted({r['backbone'] for r in rows}):
        rr = [r for r in rows if r['backbone'] == bb]
        by = per_dataset_means(rr, ['head'])
        datasets = sorted({d for v in by.values() for d in v})
        dims = {h: next((r.get('descriptor_dim') for r in rr if r['head'] == h), '-') for h in HEADS8}
        print(f'\n=== E6b backbone {bb}, frozen regime B ({len(datasets)} datasets; stage widths {rr[0].get("stage_dims")}) ===')
        print(f"{'dataset':16s}" + ''.join(f'{h:>12s}' for h in HEADS8))
        for ds in datasets:
            print(f'{ds:16s}' + ''.join(f"{by.get((h,), {}).get(ds, float('nan')):12.3f}" for h in HEADS8))
        print(f"{'MEAN':16s}" + ''.join(f"{mean([by.get((h,), {}).get(d, float('nan')) for d in datasets if d in by.get((h,), {})]):12.3f}" for h in HEADS8))
        print(f"{'dim':16s}" + ''.join(f'{str(dims[h]):>12s}' for h in HEADS8))
        ctrl = by.get(('gap_s3',), {})
        print('wins vs gap_s3: ' + ', '.join(f"{h} {sum(by.get((h,), {}).get(d, 0) > ctrl.get(d, 0) for d in datasets if d in ctrl and d in by.get((h,), {}))}/{len([d for d in datasets if d in ctrl and d in by.get((h,), {})])}" for h in HEADS8 if h != 'gap_s3'))
        fv = by.get(('fv',), {})
        common = sorted(set(fv) & set(ctrl))
        if common:
            print(f"Wilcoxon fv vs gap_s3 (n={len(common)}): p = {wilcoxon([fv[d] for d in common], [ctrl[d] for d in common]):.4f}, mean diff {mean([fv[d] - ctrl[d] for d in common]):+.4f}")
            others = [h for h in HEADS8 if h not in ('fv', 'fv_gap', 'gap_s3') and by.get((h,))]
            if others:
                best = max(others, key=lambda h: mean([by[(h,)].get(d, 0) for d in common]))
                bb_ = by[(best,)]
                print(f"Wilcoxon fv vs best non-FV head ({best}): p = {wilcoxon([fv[d] for d in common], [bb_.get(d, 0) for d in common]):.4f}, mean diff {mean([fv[d] - bb_.get(d, 0) for d in common]):+.4f}")


def baselines(path):
    rows = load(path)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r['dataset']][r.get('paper_name', r['model'])].append(r)
    for ds in sorted(by):
        print(f'\n=== Table-4 baselines, {ds} (validation-selected, mean ± std over seeds) ===')
        print(f"{'model':16s} {'seeds':>5s} {'AUC':>14s} {'ACC':>14s} {'macro-F1':>14s} {'params M':>9s}")
        for name, rs in sorted(by[ds].items()):
            def ms(k):
                v = [r[k] for r in rs]
                m = mean(v)
                s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
                return f'{m:.3f} ± {s:.3f}'
            print(f"{name:16s} {len(rs):5d} {ms('auc'):>14s} {ms('acc'):>14s} {ms('macro_f1'):>14s} {rs[0].get('n_params', 0) / 1e6:9.1f}")


def main():
    rows = load(sys.argv[1])
    e6a(rows)
    e6b(rows)
    if len(sys.argv) > 2:
        baselines(sys.argv[2])


if __name__ == '__main__':
    main()
