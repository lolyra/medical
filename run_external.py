"""E11 — zero-shot external validation of the seed-0 fine-tuned models (GAP native head
and Fisher-vector head) of ``-d <source>`` on an external set (see external.py).

Rows -> results_external.jsonl (source, external, head, auc, acc, macro_f1, balanced_acc,
per_class_recall, n_images, mapping).  In-domain test numbers are in results.jsonl.
"""
import argparse
import datetime
import json
import os
import time

import timm
import torch

from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset
from engine import evaluate
from external import load_external
from models import FisherNet, load_backbone


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--external', required=True)
    parser.add_argument('--max-images', type=int, default=None, help='evaluate a seeded subset (smoke tests)')
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg.seed)
    out_path = os.path.join(cfg.results_dir, 'results_external.jsonl')
    existing = []
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                existing.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    _, ds_info = load_dataset(cfg, shuffle=False)
    loader, info = load_external(cfg, args.external)
    if info['n_classes'] != ds_info['n_classes']:
        raise SystemExit(f'class count mismatch: source {ds_info["n_classes"]} external {info["n_classes"]}')
    if args.max_images and len(loader.dataset) > args.max_images:
        from torch.utils.data import DataLoader, Subset
        import numpy as np
        idx = np.random.default_rng(cfg.seed).choice(len(loader.dataset), args.max_images, replace=False)
        loader = DataLoader(Subset(loader.dataset, idx.tolist()), batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    print('EXTERNAL ' + json.dumps({k: v for k, v in info.items() if k != 'image_dir'}), flush=True)
    for head in ['gap', 'fv']:
        key = dict(source=cfg.dataset, external=args.external, seed=cfg.seed, head=head, image_size=cfg.image_size,
                   stages=cfg.stages, kernels=cfg.kernels, max_samples=cfg.max_samples, sampling=cfg.sampling)
        if any(all(r.get(k) == v for k, v in key.items()) for r in existing):
            continue
        model = (load_backbone(cfg, ds_info) if head == 'gap' else FisherNet(cfg, ds_info, load_classifier=True)).to(cfg.device).eval()
        t0 = time.perf_counter()
        m = evaluate(model, loader, info['task'], cfg)
        row = dict(key)
        row.update(dict(task=info['task'], auc=m['auc'], acc=m['acc'], macro_f1=m['macro_f1'], balanced_acc=m['balanced_acc'],
                        per_class_recall=m['per_class_recall'], n_images=len(loader.dataset), classes=info['classes'],
                        mapping=info['mapping'], n_excluded_isic2018=info.get('n_excluded_isic2018'),
                        eval_s=time.perf_counter() - t0, torch_version=torch.__version__, timm_version=timm.__version__,
                        code_version=code_version(), timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
        with open(out_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print('RESULT ' + json.dumps({k: row[k] for k in ['source', 'external', 'head', 'auc', 'acc', 'macro_f1', 'n_images']}), flush=True)
        del model
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
