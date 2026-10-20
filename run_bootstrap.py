"""Bootstrap confidence intervals for the E0 test metrics of one (dataset, seed).

Recomputes the test predictions of the fine-tuned backbone with its native head
(gap) and of the Fisher-vector model (fv), stores them under results/preds/, and
writes 95 % percentile bootstrap intervals (``--n-boot`` resamples of the test set,
seeded) for AUC, ACC and macro-F1 to results_ci.jsonl.
"""
import argparse
import datetime
import json
import os
import time

import numpy as np
import torch

from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset
from engine import metrics, predict
from models import FisherNet, load_backbone


def bootstrap(task, y_true, y_score, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    out = dict(auc=[], acc=[], macro_f1=[])
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, ys = y_true[idx], y_score[idx]
        try:
            m = metrics(task, yt, ys)
        except ValueError:          # a class missing from the resample (tiny test sets)
            continue
        for k in out:
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--n-boot', type=int, default=2000)
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg.seed)
    out_path = os.path.join(cfg.results_dir, 'results_ci.jsonl')
    pred_dir = os.path.join(cfg.results_dir, 'preds')
    os.makedirs(pred_dir, exist_ok=True)
    existing = []
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                existing.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    ds_data, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    for head in ['gap', 'fv']:
        key = dict(dataset=cfg.dataset, seed=cfg.seed, head=head, image_size=cfg.image_size, stages=cfg.stages,
                   kernels=cfg.kernels, max_samples=cfg.max_samples, sampling=cfg.sampling, n_boot=args.n_boot)
        if any(all(r.get(k) == v for k, v in key.items()) for r in existing):
            continue
        model = (load_backbone(cfg, ds_info) if head == 'gap' else FisherNet(cfg, ds_info, load_classifier=True)).to(cfg.device).eval()
        t0 = time.perf_counter()
        y_true, y_score = predict(model, ds_data['test'], task, cfg)
        np.savez_compressed(os.path.join(pred_dir, f'{cfg.dataset}_seed{cfg.seed}_{head}.npz'), y_true=y_true, y_score=y_score)
        point = metrics(task, y_true, y_score)
        ci = bootstrap(task, y_true, y_score, args.n_boot, cfg.seed)
        row = dict(key)
        row.update(dict(split='test', task=task, n_test=int(len(y_true)),
                        auc=point['auc'], auc_ci=ci['auc'][:2], acc=point['acc'], acc_ci=ci['acc'][:2],
                        macro_f1=point['macro_f1'], macro_f1_ci=ci['macro_f1'][:2], n_valid_resamples=ci['auc'][2],
                        elapsed_s=time.perf_counter() - t0, code_version=code_version(),
                        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
        with open(out_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'seed', 'head', 'auc', 'auc_ci', 'acc', 'acc_ci']}), flush=True)
        del model
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
