"""E12 — robustness of the fine-tuned models (seed 0) to test-time corruptions and
to input resolution, Fisher-vector head vs the backbone's native GAP head.

Corruptions are applied to the [0, 1] image after the paper's resize and before
normalisation (datasets.CORRUPTION hook), test split only, no retraining:
  noise      Gaussian noise, sigma in {0.05, 0.1}
  blur       Gaussian blur, sigma 1.5 (9x9 kernel)
  jpeg       JPEG re-encoding at quality 30
  contrast   contrast scaled by 0.5 around the mean
  downscale  224 -> 112 -> 224 with nearest-neighbour interpolation
  resolution images resized to {160, 224, 320} px instead of 224 (no crop); both
             heads accept any size: FV through a variable token count, GAP through
             adaptive pooling
Rows -> results_robust.jsonl (dataset, head, corruption, level, auc, acc, macro_f1, ...).
"""
import argparse
import copy
import datetime
import io
import json
import os
import time

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.v2 import functional as TF

import datasets
from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset
from engine import evaluate
from models import FisherNet, load_backbone

CORRUPTIONS = [
    ('clean', 0.0), ('noise', 0.05), ('noise', 0.1), ('blur', 1.5), ('jpeg', 30),
    ('contrast', 0.5), ('downscale', 112),
]
RESOLUTIONS = [160, 224, 320]


class Corruption:
    def __init__(self, name, level, seed=0):
        self.name, self.level = name, float(level)
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, x):
        if self.name == 'clean':
            return x
        if self.name == 'noise':
            return (x + self.level * torch.randn(x.shape, generator=self.g)).clamp(0, 1)
        if self.name == 'blur':
            return TF.gaussian_blur(x, kernel_size=[9, 9], sigma=[self.level, self.level])
        if self.name == 'contrast':
            return TF.adjust_contrast(x, self.level)
        if self.name == 'downscale':
            s = int(self.level)
            y = F.interpolate(x.unsqueeze(0), size=(s, s), mode='nearest')
            return F.interpolate(y, size=x.shape[-2:], mode='nearest').squeeze(0).clamp(0, 1)
        if self.name == 'jpeg':
            u8 = (x * 255).round().clamp(0, 255).to(torch.uint8)
            arr = u8.permute(1, 2, 0).numpy()
            img = Image.fromarray(arr[:, :, 0] if arr.shape[2] == 1 else arr)
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=int(self.level))
            buf.seek(0)
            dec = np.asarray(Image.open(buf).convert('L' if arr.shape[2] == 1 else 'RGB'))
            if dec.ndim == 2:
                dec = dec[:, :, None]
            return torch.from_numpy(dec).permute(2, 0, 1).float() / 255.0
        raise ValueError(self.name)


def read_rows(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--only', nargs='*', default=None, help='corruption names to run')
    parser.add_argument('--no-resolution', action='store_true')
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.num_workers = 0                       # deterministic corruptions (single process)
    seed_everything(cfg.seed)
    out_path = os.path.join(cfg.results_dir, 'results_robust.jsonl')
    _, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    if ds_info['n_dims'] == 3:
        raise SystemExit('robustness runs on 2D datasets')
    gap_model = load_backbone(cfg, ds_info).to(cfg.device).eval()
    fv_model = FisherNet(cfg, ds_info, load_classifier=True).to(cfg.device).eval()
    models = dict(gap=gap_model, fv=fv_model)
    done = read_rows(out_path)

    def run(name, level, loader_cfg):
        for head, model in models.items():
            key = dict(dataset=cfg.dataset, seed=cfg.seed, head=head, corruption=name, level=float(level),
                       image_size=cfg.image_size, stages=cfg.stages, kernels=cfg.kernels, max_samples=cfg.max_samples)
            if any(all(r.get(k) == v for k, v in key.items()) for r in done):
                continue
            datasets.CORRUPTION = Corruption(name, level) if name in {c[0] for c in CORRUPTIONS} else None
            ds_data, _ = load_dataset(loader_cfg, shuffle=False)
            t0 = time.perf_counter()
            m = evaluate(model, ds_data['test'], task, cfg)
            datasets.CORRUPTION = None
            row = dict(key)
            row.update(dict(split='test', task=task, input_size=loader_cfg.image_size,
                            auc=m['auc'], acc=m['acc'], macro_f1=m['macro_f1'], balanced_acc=m['balanced_acc'],
                            per_class_recall=m['per_class_recall'], n_test=len(ds_data['test'].dataset),
                            eval_s=time.perf_counter() - t0,
                            torch_version=torch.__version__, timm_version=timm.__version__, code_version=code_version(),
                            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
            with open(out_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
            print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'head', 'corruption', 'level', 'input_size', 'auc', 'acc', 'macro_f1']}), flush=True)

    todo = [c for c in CORRUPTIONS if args.only is None or c[0] in args.only]
    for name, level in todo:
        run(name, level, cfg)
    if not args.no_resolution and (args.only is None or 'resolution' in args.only):
        for r in RESOLUTIONS:
            loader_cfg = copy.copy(cfg)
            loader_cfg.image_size = r
            run('resolution', r, loader_cfg)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
