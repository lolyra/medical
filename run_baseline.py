"""Table-4 baselines re-run with validation-based checkpoint selection.

The submitted paper's baseline script (legacy/test.py) evaluated the test set
after every epoch and kept the best test score.  Here each timm model is
fine-tuned with the same recipe as that script (Adam, lr 1e-4, MultiStepLR at
50 % / 75 %, batch 16, no augmentation) for ``--net-epochs`` epochs, the
checkpoint with the best validation AUC + ACC is kept, and the test set is
evaluated once.  One JSON line per (dataset, model, seed) in results_baselines.jsonl.

Models (timm names) and the paper's rows:
  hiera_tiny_224.mae_in1k_ft_in1k        Hiera-T
  mobilenetv4_hybrid_medium.e500_r224_in1k   MNv4-Hybrid-M
  mambaout_tiny.in1k                     MambaOut-T
  MogaNet-T and ResGANet-101 are not in timm: their published numbers are kept
  and marked as such in the paper.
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
from engine import evaluate, fit
from models import count_params

BASELINES = {
    'hiera_tiny_224.mae_in1k_ft_in1k': 'Hiera-T',
    'mobilenetv4_hybrid_medium.e500_r224_in1k': 'MNv4-Hybrid-M',
    'mambaout_tiny.in1k': 'MambaOut-T',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'radam'])
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg.seed)
    out_path = os.path.join(cfg.results_dir, 'results_baselines.jsonl')
    key = dict(dataset=cfg.dataset, model=cfg.model, seed=cfg.seed, image_size=cfg.image_size,
               net_epochs=cfg.net_epochs, optimizer=args.optimizer, lr=args.lr)
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if all(r.get(k) == v for k, v in key.items()):
                print('exists: ' + json.dumps(key), flush=True)
                return
    print('CONFIG ' + json.dumps(dict(cfg.as_dict(), optimizer=args.optimizer, lr=args.lr)), flush=True)
    ds_data, ds_info = load_dataset(cfg)
    task = ds_info['task']
    if ds_info['n_dims'] == 3:
        raise SystemExit('baselines are 2D models')
    model = timm.create_model(cfg.model, pretrained=True, num_classes=ds_info['n_classes'],
                              in_chans=ds_info['n_channels']).to(cfg.device)
    if cfg.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    ckpt = cfg.backbone_path
    info = fit(model, ds_data, task, cfg, cfg.net_epochs, args.lr, ckpt, f'{cfg.model}', optimizer=args.optimizer)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    val = evaluate(model, ds_data['val'], task, cfg)
    t0 = time.perf_counter()
    test = evaluate(model, ds_data['test'], task, cfg)
    row = dict(key)
    row.update(dict(
        paper_name=BASELINES.get(cfg.model, cfg.model), split='test', task=task,
        auc=test['auc'], acc=test['acc'], macro_f1=test['macro_f1'], balanced_acc=test['balanced_acc'],
        per_class_recall=test['per_class_recall'], val_auc=val['auc'], val_acc=val['acc'],
        n_params=count_params(model), train_s=info['train_s'], best_epoch=info['best_epoch'],
        test_infer_s=time.perf_counter() - t0, n_test=len(ds_data['test'].dataset),
        peak_gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if cfg.device == 'cuda' else None,
        torch_version=torch.__version__, timm_version=timm.__version__, code_version=code_version(),
        device=torch.cuda.get_device_name(0) if cfg.device == 'cuda' else 'cpu',
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    ))
    with open(out_path, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'model', 'seed', 'val_auc', 'auc', 'acc', 'macro_f1']}), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
