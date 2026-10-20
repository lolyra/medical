"""Summarise results_robust.jsonl (E12 + E12b): AUC / ACC per corruption and input
resolution for the GAP head, the single-resolution Fisher-vector head and, when present,
the E12b multi-resolution-GMM variants; drops relative to the clean 224-px test set.
Stdlib only.

Usage: python3 -I summarize_robust.py results_robust.jsonl
"""
import json
import sys
from collections import defaultdict

VARIANT_ORDER = ['gap', 'fv', 'fv_multires_gmm', 'fv_multires_gmm_multires_train']
LABELS = {'gap': 'GAP (native head)', 'fv': 'FV, 224-px GMM (paper)',
          'fv_multires_gmm': 'FV, multi-res GMM', 'fv_multires_gmm_multires_train': 'FV, multi-res GMM + multi-res train'}


def variant_of(r):
    return r.get('variant') or r['head']


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    # (dataset, variant) -> (corruption, level) -> list of rows (one per classifier seed)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r['dataset'], variant_of(r))][(r['corruption'], float(r['level']))].append(r)
    datasets = sorted({d for d, _ in by})
    variants = [v for v in VARIANT_ORDER if any((d, v) in by for d in datasets)]
    conds = sorted({c for v in by.values() for c in v}, key=lambda c: (c[0] != 'clean', c[0], c[1]))
    clean = ('clean', 0.0)

    def mean(rs, metric):
        return sum(r[metric] for r in rs) / len(rs)

    for metric in ['auc', 'acc', 'balanced_acc', 'macro_f1']:
        print(f'\n=== {metric}: value (drop vs clean); mean over classifier seeds where several ===')
        print(f"{'dataset':16s} {'variant':32s} " + ''.join(f'{c[0]}@{c[1]:g}'.rjust(16) for c in conds))
        for ds in datasets:
            for v in variants:
                m = by.get((ds, v))
                if not m:
                    continue
                base = mean(m[clean], metric) if clean in m else None
                cells = []
                for c in conds:
                    rs = m.get(c)
                    if not rs:
                        cells.append('-'.rjust(16))
                    elif base is None or c == clean:
                        cells.append(f'{mean(rs, metric):.3f}'.rjust(16))
                    else:
                        cells.append(f'{mean(rs, metric):.3f} ({mean(rs, metric) - base:+.3f})'.rjust(16))
                print(f'{ds:16s} {v:32s} ' + ''.join(cells))
        print('mean drop over datasets:')
        for c in conds:
            if c == clean:
                continue
            parts = []
            for v in variants:
                d = []
                for ds in datasets:
                    m = by.get((ds, v))
                    if m and c in m and clean in m:
                        d.append(mean(m[c], metric) - mean(m[clean], metric))
                parts.append(f'{v} {sum(d) / len(d):+.3f}' if d else f'{v} -')
            print(f"  {c[0]}@{c[1]:g}: " + '  '.join(parts))

    # E12b success criterion: FV with the multi-res GMM within 0.02 AUC of its clean value at 160 / 320 px
    if 'fv_multires_gmm' in variants:
        print('\n=== E12b criterion: AUC at 160 / 320 px minus clean 224-px AUC (success: both >= -0.02) ===')
        print(f"{'dataset':16s} {'variant':32s} {'@160':>10s} {'@320':>10s} {'ok':>4s}")
        for ds in datasets:
            for v in ['fv', 'fv_multires_gmm', 'fv_multires_gmm_multires_train']:
                m = by.get((ds, v))
                if not m or clean not in m:
                    continue
                base = mean(m[clean], 'auc')
                d160 = mean(m[('resolution', 160.0)], 'auc') - base if ('resolution', 160.0) in m else float('nan')
                d320 = mean(m[('resolution', 320.0)], 'auc') - base if ('resolution', 320.0) in m else float('nan')
                ok = 'yes' if (d160 >= -0.02 and d320 >= -0.02) else 'no'
                print(f'{ds:16s} {v:32s} {d160:+10.3f} {d320:+10.3f} {ok:>4s}')
        print('\nlabels: ' + '; '.join(f'{k} = {v}' for k, v in LABELS.items()))


if __name__ == '__main__':
    main()
