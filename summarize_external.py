"""Summarise results_external.jsonl (E11) next to the in-domain test numbers of
results.jsonl (seed 0): AUC / ACC / macro-F1 in-domain vs external, GAP vs FV.  Stdlib only.

Usage: python3 -I summarize_external.py results_external.jsonl results.jsonl
"""
import json
import sys


def main():
    ext = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    e0 = [json.loads(l) for l in open(sys.argv[2]) if l.strip()] if len(sys.argv) > 2 else []
    indom = {(r['dataset'], r['head']): r for r in e0 if r.get('seed') == 0}
    print(f"{'source':12s} {'external':14s} {'head':4s} {'n':>6s} {'AUC in':>7s} {'AUC ext':>8s} {'ACC in':>7s} {'ACC ext':>8s} {'F1 in':>7s} {'F1 ext':>7s}   per-class recall (external)")
    for r in sorted(ext, key=lambda r: (r['source'], r['external'], r['head'])):
        i = indom.get((r['source'], r['head']), {})
        print(f"{r['source']:12s} {r['external']:14s} {r['head']:4s} {r['n_images']:6d} {i.get('auc', float('nan')):7.3f} {r['auc']:8.3f} {i.get('acc', float('nan')):7.3f} {r['acc']:8.3f} {i.get('macro_f1', float('nan')):7.3f} {r['macro_f1']:7.3f}   {[round(x, 2) for x in r['per_class_recall']]}")
    for r in ext:
        print(f"\n{r['source']} -> {r['external']}: {r['mapping']}" + (f" (excluded ISIC2018 ids: {r['n_excluded_isic2018']})" if r.get('n_excluded_isic2018') else ''))
        break


if __name__ == '__main__':
    main()
