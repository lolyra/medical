"""Training / evaluation loops and metrics."""
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)
from tqdm import tqdm

from config import Config


def _criterion_and_targets(task, outputs, targets, device):
    if task == 'multi-label, binary-class':
        return torch.nn.BCEWithLogitsLoss(), targets.to(torch.float32).to(device)
    if targets.dim() == 2:
        targets = torch.squeeze(targets, 1).long()
    return torch.nn.CrossEntropyLoss(), targets.to(device)


def train_epoch(model, loader, task, optimizer, cfg: Config, desc='train'):
    model.train()
    losses = []
    pbar = tqdm(total=len(loader.dataset), ascii=' >=', desc=desc, mininterval=5, leave=False)
    for inputs, targets in loader:
        optimizer.zero_grad()
        outputs = model(inputs.to(cfg.device, non_blocking=True))
        criterion, targets = _criterion_and_targets(task, outputs, targets, cfg.device)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        pbar.update(outputs.shape[0])
    pbar.close()
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, loader, task, cfg: Config):
    model.eval()
    y_score, y_true = [], []
    for inputs, targets in loader:
        outputs = model(inputs.to(cfg.device, non_blocking=True))
        if task == 'multi-label, binary-class':
            outputs = torch.sigmoid(outputs)
        else:
            outputs = torch.softmax(outputs, dim=1)
        y_score.append(outputs.cpu())
        y_true.append(targets)
    y_score = torch.cat(y_score, 0).numpy()
    y_true = torch.cat(y_true, 0).numpy()
    return y_true, y_score


def metrics(task, y_true, y_score):
    """AUC, ACC (MedMNIST conventions), macro F1, balanced accuracy, per-class recall."""
    if task == 'multi-label, binary-class':
        y_pred = (y_score > 0.5).astype(int)
        auc = float(roc_auc_score(y_true, y_score, average='macro'))
        acc = float((y_pred == y_true).mean())                   # per-label average, as in MedMNIST
        f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
        bal = float(np.mean([balanced_accuracy_score(y_true[:, j], y_pred[:, j]) for j in range(y_true.shape[1])]))
        rec = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
        return dict(auc=auc, acc=acc, macro_f1=f1, balanced_acc=bal, per_class_recall=rec)

    y_true = y_true.reshape(-1).astype(int)
    y_pred = np.argmax(y_score, axis=1)
    if task == 'binary-class':
        auc = float(roc_auc_score(y_true, y_score[:, 1]))
    else:
        auc = float(roc_auc_score(y_true, y_score, multi_class='ovr'))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    bal = float(balanced_accuracy_score(y_true, y_pred))
    rec = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    return dict(auc=auc, acc=acc, macro_f1=f1, balanced_acc=bal, per_class_recall=rec)


def evaluate(model, loader, task, cfg: Config):
    t0 = time.perf_counter()
    y_true, y_score = predict(model, loader, task, cfg)
    elapsed = time.perf_counter() - t0
    m = metrics(task, y_true, y_score)
    m['infer_s'] = elapsed
    return m


@torch.no_grad()
def encode_loader(model, loader, cfg: Config):
    """Pre-compute Fisher vectors (and labels) for a whole loader."""
    model.eval()
    xs, ys = [], []
    for inputs, targets in tqdm(loader, desc='encode', ascii=' >=', mininterval=5, leave=False):
        xs.append(model.encode(inputs.to(cfg.device, non_blocking=True)).cpu())
        ys.append(targets)
    return torch.cat(xs, 0), torch.cat(ys, 0)


class TensorBatches:
    """Mini-batches over pre-computed features, mimicking a DataLoader (seeded shuffle)."""

    def __init__(self, x, y, batch_size, shuffle, seed):
        self.x, self.y, self.bs, self.shuffle = x, y, batch_size, shuffle
        self.g = torch.Generator().manual_seed(seed)
        self.dataset = x  # len() compatibility with the training loop

    def __len__(self):
        return (len(self.x) + self.bs - 1) // self.bs

    def __iter__(self):
        idx = torch.randperm(len(self.x), generator=self.g) if self.shuffle else torch.arange(len(self.x))
        for i in range(0, len(idx), self.bs):
            j = idx[i:i + self.bs]
            yield self.x[j], self.y[j]


def fit(model, ds_data, task, cfg: Config, epochs, lr, save_path, desc, optimizer='radam'):
    """RAdam (or Adam) + MultiStepLR(50 %, 75 %); keeps the checkpoint with the best val AUC+ACC."""
    opt_cls = {'radam': torch.optim.RAdam, 'adam': torch.optim.Adam}[optimizer]
    optimizer = opt_cls(model.parameters(), lr=lr)
    milestones = [int(0.5 * epochs), int(0.75 * epochs)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    best, best_epoch, history = -1.0, -1, []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        loss = train_epoch(model, ds_data['train'], task, optimizer, cfg, desc=f'{desc} ep{epoch + 1}')
        val = evaluate(model, ds_data['val'], task, cfg)
        scheduler.step()
        score = val['auc'] + val['acc']
        history.append(dict(epoch=epoch + 1, loss=loss, val_auc=val['auc'], val_acc=val['acc']))
        print(f'[{desc}] epoch {epoch + 1}/{epochs} loss {loss:.4f} val auc {val["auc"]:.4f} acc {val["acc"]:.4f}', flush=True)
        if score > best:
            best, best_epoch = score, epoch + 1
            torch.save(model.state_dict(), save_path)
    return dict(train_s=time.perf_counter() - t0, best_epoch=best_epoch, history=history)
