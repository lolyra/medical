"""Summarise results_robust.jsonl (E12): AUC / ACC per corruption, FV head vs GAP head,
and the drop relative to the clean test set.  Stdlib only.

Usage: python3 -I summarize_robust.py results_robust.jsonl
"""
import json
import sys
from collections import defaultdict


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    by = defaultdict(dict)   # (dataset, head) -> (corruption, level) -> row
    for r in rows:
        by[(r['dataset'], r['head'])][(r['corruption'], r['level'])] = r
    datasets = sorted({d for d, _ in by})
    conds = sorted({c for v in by.values() for c in v}, key=lambda c: (c[0] != 'clean', c[0], c[1]))
    for metric in ['auc', 'acc', 'macro_f1']:
        print(f'\n=== {metric}: value (drop vs clean) ===')
        print(f"{'dataset':16s} {'head':4s} " + ''.join(f'{c[0]}@{c[1]:g}'.rjust(18) for c in conds))
        for ds in datasets:
            for head in ['gap', 'fv']:
                m = by.get((ds, head), {})
                clean = m.get(('clean', 0.0), {}).get(metric)
                cells = []
                for c in conds:
                    r = m.get(c)
                    if r is None:
                        cells.append('-'.rjust(18))
                    elif clean is None or c[0] == 'clean':
                        cells.append(f"{r[metric]:.3f}".rjust(18))
                    else:
                        cells.append(f"{r[metric]:.3f} ({r[metric] - clean:+.3f})".rjust(18))
                print(f'{ds:16s} {head:4s} ' + ''.join(cells))
        # mean drop over datasets, FV vs GAP
        print('mean drop over datasets:')
        for c in conds:
            if c[0] == 'clean':
                continue
            drops = {}
            for head in ['gap', 'fv']:
                v = []
                for ds in datasets:
                    m = by.get((ds, head), {})
                    if c in m and ('clean', 0.0) in m:
                        v.append(m[c][metric] - m[('clean', 0.0)][metric])
                drops[head] = sum(v) / len(v) if v else float('nan')
            print(f"  {c[0]}@{c[1]:g}: gap {drops['gap']:+.3f}  fv {drops['fv']:+.3f}  (fv - gap {drops['fv'] - drops['gap']:+.3f})")


if __name__ == '__main__':
    main()
