"""Summarise results_fairness.jsonl: per set, attribute and group, GAP and FV macro OvR AUC
and balanced accuracy (mean over seeds, with the seed-0 bootstrap interval), the FV - GAP
difference with its seed-0 paired bootstrap interval, and the class mix.  Stdlib only.

Usage: python3 -I summarize_fairness.py results_fairness.jsonl [--metric auc|bacc|macro_f1] [--md]
"""
import json
import statistics
import sys

CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']


def fmt_ci(ci):
    return f'[{ci[0]:.3f}, {ci[1]:.3f}]' if ci and ci[0] is not None else '--'


def main():
    path = sys.argv[1]
    metric = sys.argv[sys.argv.index('--metric') + 1] if '--metric' in sys.argv else 'auc'
    md = '--md' in sys.argv
    rows = [json.loads(l) for l in open(path) if l.strip()]
    keys = sorted({(r['set'], r['attribute'], r['group']) for r in rows},
                  key=lambda k: (k[0], ['all', 'sex', 'age_band', 'site'].index(k[1]), k[2]))
    for s in sorted({k[0] for k in keys}):
        title = f'{s}: {metric} (mean over seeds; CI = seed-0 95 % bootstrap)'
        if md:
            print(f'\n### {title}\n')
            print('| attribute | group | n | GAP | FV | FV - GAP | CI of diff | MEL % | NV % | seeds |')
            print('|---|---|---:|---:|---:|---:|---|---:|---:|---:|')
        else:
            print(f'\n== {title}')
            print(f"{'attribute':9s} {'group':16s} {'n':>6s} {'GAP':>7s} {'FV':>7s} {'FV-GAP':>7s} {'CI of diff':>17s} {'MEL%':>5s} {'NV%':>5s} seeds")
        for (set_name, attribute, group) in keys:
            if set_name != s:
                continue
            rr = [r for r in rows if (r['set'], r['attribute'], r['group']) == (set_name, attribute, group)]
            seeds = sorted({r['seed'] for r in rr})
            r0 = next((r for r in rr if r['seed'] == min(seeds)), rr[0])
            gap = statistics.mean(r[f'gap_{metric}'] for r in rr)
            fv = statistics.mean(r[f'fv_{metric}'] for r in rr)
            diff = statistics.mean(r[f'diff_{metric}'] for r in rr)
            cc = r0['class_counts']
            n = r0['n']
            mel, nv = 100 * cc[0] / n, 100 * cc[1] / n
            ci = fmt_ci(r0.get(f'diff_{metric}_ci'))
            if md:
                print(f'| {attribute} | {group} | {n} | {gap:.3f} | {fv:.3f} | {diff:+.3f} | {ci} | {mel:.0f} | {nv:.0f} | {len(seeds)} |')
            else:
                print(f'{attribute:9s} {group:16s} {n:6d} {gap:7.3f} {fv:7.3f} {diff:+7.3f} {ci:>17s} {mel:5.0f} {nv:5.0f} {seeds}')


if __name__ == '__main__':
    main()
