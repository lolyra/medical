"""Pooling-head ablation (E1 + E3) for one (dataset, regime).

  1. cache frozen-backbone features (features.py)
  2. for every head: grid search lr x weight-decay on the validation set with
     classifier seed 0, then re-train the selected configuration with seeds 1, 2
  3. one JSON line per (head, lr, wd, clf_seed) in results_heads.jsonl

Regime A = seed-0 fine-tuned backbone (E0), regime B = ImageNet-pretrained backbone.
Tier 1 = all heads, full grid, 3 classifier seeds.  Tier 2 (the four largest
MedMNIST sets) = pooled heads only, one configuration, 10 epochs, seed 0.
"""
import argparse
import copy
import datetime
import json
import os
import time

import numpy as np
import timm
import torch

from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset
from engine import metrics
from features import extract_features, gmm_path_for_regime, load_pooled, load_tokens
from heads import ALL_HEADS, POOLED_HEADS, TOKEN_HEADS, HeadModel

TIER1 = ['breastmnist', 'retinamnist', 'pneumoniamnist', 'dermamnist', 'bloodmnist',
         'organmnist3d', 'nodulemnist3d', 'fracturemnist3d', 'adrenalmnist3d', 'vesselmnist3d',
         'synapsemnist3d', 'organsmnist', 'organcmnist', 'organamnist', 'isic2018', 'covidct']
TIER2 = ['chestmnist', 'pathmnist', 'octmnist', 'tissuemnist']
GRID_FULL = [(lr, wd) for lr in (1e-4, 3e-4, 1e-3) for wd in (0.0, 1e-4)]
GRID_TIER2 = [(1e-4, 0.0)]


# --------------------------------------------------------------------------
# results file
# --------------------------------------------------------------------------
RESULTS_FILE = 'results_heads.jsonl'
EXPERIMENT = None       # e.g. 'E6b' when run for other backbones (set from the CLI)


def results_path(cfg):
    return os.path.join(cfg.results_dir, RESULTS_FILE)


def row_key(cfg, regime, tier, head, lr, wd, clf_seed):
    return dict(dataset=cfg.dataset, regime=regime, tier=tier, head=head, lr=lr, wd=wd, clf_seed=clf_seed,
                image_size=cfg.image_size, stages=cfg.stages, kernels=cfg.kernels,
                max_samples=cfg.max_samples, sampling=cfg.sampling, backbone_seed=cfg.seed, model=cfg.model)


def read_rows(cfg):
    rows = []
    if os.path.exists(results_path(cfg)):
        with open(results_path(cfg)) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def find_row(rows, key):
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            return r
    return None


def append_row(cfg, row):
    with open(results_path(cfg), 'a') as f:
        f.write(json.dumps(row) + '\n')


def mark_selected(cfg, key):
    """Rewrite the file atomically with ``selected=True`` on the row matching ``key``."""
    rows = read_rows(cfg)
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            r['selected'] = True
    tmp = results_path(cfg) + '.tmp'
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    os.replace(tmp, results_path(cfg))


# --------------------------------------------------------------------------
# batching over cached features
# --------------------------------------------------------------------------
class DescriptorBatches:
    def __init__(self, x, y, batch_size, shuffle, seed):
        self.x, self.y, self.bs, self.shuffle = x, y, batch_size, shuffle
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        n = len(self.x)
        idx = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.bs):
            j = idx[i:i + self.bs]
            yield (self.x[j],), self.y[j]


class TokenBatches:
    def __init__(self, s3, s4, y, batch_size, shuffle, seed):
        self.s3, self.s4, self.y, self.bs, self.shuffle = s3, s4, y, batch_size, shuffle
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        n = len(self.y)
        idx = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.bs):
            j = np.sort(idx[i:i + self.bs].numpy())
            s3 = torch.from_numpy(np.ascontiguousarray(self.s3[j])).float()
            s4 = torch.from_numpy(np.ascontiguousarray(self.s4[j])).float()
            yield (s3, s4), self.y[j]


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def loss_and_targets(task, outputs, targets, device):
    if task == 'multi-label, binary-class':
        return torch.nn.BCEWithLogitsLoss(), targets.to(torch.float32).to(device)
    if targets.dim() == 2:
        targets = targets.squeeze(1)
    return torch.nn.CrossEntropyLoss(), targets.long().to(device)


@torch.no_grad()
def predict(model, batches, task, device):
    model.eval()
    scores, trues = [], []
    for inputs, y in batches:
        out = model(*[t.to(device, non_blocking=True) for t in inputs])
        out = torch.sigmoid(out) if task == 'multi-label, binary-class' else torch.softmax(out, dim=1)
        scores.append(out.cpu())
        trues.append(y)
    return torch.cat(trues, 0).numpy(), torch.cat(scores, 0).numpy()


def train_head(model, batches, task, epochs, lr, wd, device, desc):
    optimizer = torch.optim.RAdam(model.parameters(), lr=lr, weight_decay=wd, decoupled_weight_decay=True)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(0.5 * epochs), int(0.75 * epochs)], gamma=0.1)
    best, best_epoch, best_state, history = -1.0, -1, None, []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        losses = []
        for inputs, y in batches['train']:
            optimizer.zero_grad()
            out = model(*[t.to(device, non_blocking=True) for t in inputs])
            criterion, y = loss_and_targets(task, out, y, device)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        y_true, y_score = predict(model, batches['val'], task, device)
        val = metrics(task, y_true, y_score)
        score = val['auc'] + val['acc']
        history.append(dict(epoch=epoch + 1, loss=float(np.mean(losses)), val_auc=val['auc'], val_acc=val['acc']))
        if score > best:
            best, best_epoch = score, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            best_val = val
    print(f'[{desc}] best epoch {best_epoch}/{epochs} val auc {best_val["auc"]:.4f} acc {best_val["acc"]:.4f} ({time.perf_counter() - t0:.0f}s)', flush=True)
    model.load_state_dict(best_state)
    return dict(train_s=time.perf_counter() - t0, best_epoch=best_epoch, history=history, val=best_val)


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--regime', required=True, choices=['A', 'B'])
    parser.add_argument('--tier', type=int, default=None, choices=[1, 2])
    parser.add_argument('--heads', nargs='*', default=None)
    parser.add_argument('--grid', type=str, default=None, help='"lr:wd,lr:wd" overrides the tier grid')
    parser.add_argument('--extra-seeds', nargs='*', type=int, default=None)
    parser.add_argument('--head-epochs', type=int, default=None)
    parser.add_argument('--extract-batch', type=int, default=64)
    parser.add_argument('--results-file', type=str, default=None, help='defaults to results_heads.jsonl')
    parser.add_argument('--experiment', type=str, default=None, help='tag stored in every row (e.g. E6b)')
    args = parser.parse_args()
    global RESULTS_FILE, EXPERIMENT
    if args.results_file:
        RESULTS_FILE = args.results_file
    EXPERIMENT = args.experiment
    cfg = config_from_args(args)
    cfg.batch_size = args.extract_batch
    seed_everything(cfg.seed)
    regime = args.regime
    tier = args.tier or (2 if cfg.dataset in TIER2 else 1)
    heads = args.heads or (ALL_HEADS if tier == 1 else POOLED_HEADS)
    if args.grid:
        grid = [(float(a), float(b)) for a, b in (g.split(':') for g in args.grid.split(','))]
    else:
        grid = GRID_FULL if tier == 1 else GRID_TIER2
    extra_seeds = args.extra_seeds if args.extra_seeds is not None else ([1, 2] if tier == 1 else [])
    epochs = args.head_epochs or (20 if tier == 1 else 10)
    device = cfg.device
    print('CONFIG ' + json.dumps(dict(cfg.as_dict(), regime=regime, tier=tier, heads=heads, grid=grid,
                                      extra_seeds=extra_seeds, head_epochs=epochs)), flush=True)

    # ---- 1. features ----------------------------------------------------
    ds_data, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    need_tokens = any(h in TOKEN_HEADS for h in heads)
    finfo = extract_features(cfg, ds_info, ds_data, regime, store_tokens=need_tokens)
    del ds_data
    pooled = {s: load_pooled(cfg, regime, s) for s in ['train', 'val', 'test']}
    ys = {s: torch.from_numpy(pooled[s]['y']) for s in pooled}
    tokens = {}
    if need_tokens:
        tokens = {s: load_tokens(cfg, regime, s, in_memory=True) for s in pooled}
    gmm_params = np.load(gmm_path_for_regime(cfg, regime))
    gmm_meta = finfo.get('gmm_meta', {})
    dims = (int(finfo['shapes']['train']['s3'][1]), int(finfo['shapes']['train']['s4'][1]))

    def descriptor(head, split):
        p = pooled[split]
        if head == 'gap_ms_proj':
            return torch.from_numpy(p['gap_ms'])
        if head == 'fv_gap':
            return torch.from_numpy(np.concatenate([p['fv'], p['gap_ms']], 1))
        return torch.from_numpy(p[head])

    # batch size: at most 256 (pooled) / 64 (token heads), but small enough that every
    # dataset gets >= 32 optimizer steps per epoch (BreastMNIST has 546 training images:
    # a fixed batch of 256 would give 60 steps in 20 epochs, far too few to train a
    # 6160-d head; the E0 recipe used ~680 steps there).
    n_train = int(len(ys['train']))
    bs_pooled = int(min(256, max(16, n_train // 32)))
    bs_token = int(min(64, max(16, n_train // 32)))
    print(f'batch sizes: pooled {bs_pooled}, token heads {bs_token} (n_train={n_train})', flush=True)

    def make_batches(head, split, shuffle, seed):
        if head in TOKEN_HEADS:
            s3, s4 = tokens[split]
            return TokenBatches(s3, s4, ys[split], bs_token, shuffle, seed)
        return DescriptorBatches(descriptor(head, split), ys[split], bs_pooled, shuffle, seed)

    def run_one(head, lr, wd, clf_seed, selected):
        key = row_key(cfg, regime, tier, head, lr, wd, clf_seed)
        if find_row(read_rows(cfg), key) is not None:
            return find_row(read_rows(cfg), key)
        seed_everything(clf_seed)
        in_dim = None if head in TOKEN_HEADS else descriptor(head, 'train').shape[1]
        fv_dim = int(pooled['train']['fv'].shape[1])
        model = HeadModel(head, ds_info['n_classes'], in_dim=in_dim, gmm_params=gmm_params, dims=dims,
                          proj_dim=fv_dim).to(device)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        batches = dict(train=make_batches(head, 'train', True, clf_seed), val=make_batches(head, 'val', False, clf_seed))
        info = train_head(model, batches, task, epochs, lr, wd, device, f'{cfg.dataset}/{regime}/{head} lr={lr} wd={wd} s={clf_seed}')
        t0 = time.perf_counter()
        y_true, y_score = predict(model, make_batches(head, 'test', False, clf_seed), task, device)
        test = metrics(task, y_true, y_score)
        row = dict(key)
        if EXPERIMENT:
            row['experiment'] = EXPERIMENT
        row['backbone'] = cfg.model
        row['stage_dims'] = list(dims)
        row.update(dict(
            split='test', task=task, selected=selected, head_epochs=epochs,
            val_auc=info['val']['auc'], val_acc=info['val']['acc'],
            auc=test['auc'], acc=test['acc'], macro_f1=test['macro_f1'], balanced_acc=test['balanced_acc'],
            per_class_recall=test['per_class_recall'], descriptor_dim=int(model.descriptor_dim),
            batch_size=bs_token if head in TOKEN_HEADS else bs_pooled,
            n_head_params=int(sum(p.numel() for p in model.parameters())),
            train_s=info['train_s'], best_epoch=info['best_epoch'], test_infer_s=time.perf_counter() - t0,
            feature_extract_s=finfo.get('feature_extract_s'), gmm_fit_s=gmm_meta.get('gmm_fit_s'),
            gmm_n_tokens=gmm_meta.get('gmm_n_tokens'),
            peak_gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if device == 'cuda' else None,
            n_train=int(len(ys['train'])), n_val=int(len(ys['val'])), n_test=int(len(ys['test'])),
            torch_version=torch.__version__, timm_version=timm.__version__, code_version=code_version(),
            device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        ))
        append_row(cfg, row)
        print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'regime', 'head', 'lr', 'wd', 'clf_seed', 'val_auc', 'auc', 'acc', 'macro_f1']}), flush=True)
        del model
        return row

    # ---- 2. heads --------------------------------------------------------
    for head in heads:
        # grid with classifier seed 0
        grid_rows = [run_one(head, lr, wd, 0, selected=(len(grid) == 1)) for lr, wd in grid]
        best = max(grid_rows, key=lambda r: r['val_auc'] + r['val_acc'])
        if len(grid) > 1 and not best.get('selected'):
            mark_selected(cfg, row_key(cfg, regime, tier, head, best['lr'], best['wd'], 0))
        print(f'SELECTED {cfg.dataset}/{regime}/{head}: lr={best["lr"]} wd={best["wd"]} (val auc {best["val_auc"]:.4f} acc {best["val_acc"]:.4f})', flush=True)
        for s in extra_seeds:
            run_one(head, best['lr'], best['wd'], s, selected=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
