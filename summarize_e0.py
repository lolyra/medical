"""Summarise E0 rows (results.jsonl): per dataset and head, mean +/- std over seeds.

Usage: python3 -I summarize_e0.py results.jsonl [--seeds 0,1,2] [dataset ...]
Stdlib only.
"""
import json
import math
import sys
from collections import defaultdict

METRICS = ['auc', 'acc', 'macro_f1', 'balanced_acc']


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, s


def main():
    args = sys.argv[1:]
    seeds = None
    if '--seeds' in args:
        i = args.index('--seeds')
        seeds = {int(x) for x in args[i + 1].split(',')}
        del args[i:i + 2]
    path = args[0]
    only = set(args[1:])
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r.get('split', 'test') == 'test' and (not only or r['dataset'] in only)
            and (seeds is None or r['seed'] in seeds)]
    by = defaultdict(lambda: defaultdict(dict))   # dataset -> head -> seed -> row (last wins)
    for r in rows:
        by[r['dataset']][r['head']][r['seed']] = r
    for ds in sorted(by):
        print(f'=== {ds} ===')
        print(f"{'head':6s} {'seeds':>5s} " + ' '.join(f'{m:>18s}' for m in METRICS) + '   per-class recall (mean)')
        for head in sorted(by[ds]):
            seeds = by[ds][head]
            vals = {m: [seeds[s][m] for s in sorted(seeds)] for m in METRICS}
            cells = []
            for m in METRICS:
                mu, sd = mean_std(vals[m])
                cells.append(f'{mu:.3f} ± {sd:.3f}'.rjust(18))
            rec = [seeds[s].get('per_class_recall') for s in sorted(seeds)]
            rec = [r for r in rec if r]
            rec_mean = [sum(x) / len(rec) for x in zip(*rec)] if rec else []
            print(f"{head:6s} {len(seeds):>5d} " + ' '.join(cells) + '   ' + str([round(x, 2) for x in rec_mean]))
        if 'fv' in by[ds] and 'gap' in by[ds]:
            common = sorted(set(by[ds]['fv']) & set(by[ds]['gap']))
            d = [by[ds]['fv'][s]['auc'] - by[ds]['gap'][s]['auc'] for s in common]
            if d:
                mu, sd = mean_std(d)
                print(f"fv - gap AUC over {len(d)} paired seeds: {mu:+.3f} ± {sd:.3f}; fv wins {sum(x > 0 for x in d)}/{len(d)}")
        print()


if __name__ == '__main__':
    main()
