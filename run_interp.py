"""E9 — interpretability and failure cases for one dataset (seed-0 fine-tuned models).

Outputs under results/figures/<dataset>/ and results/:
  confusion_<dataset>_{gap,fv}.csv / .png     test confusion matrices
  failures_<dataset>.png                      N misclassified test images (FV model) with
                                              Grad-CAM (GAP model), Grad-CAM (FV model) and the
                                              FV token-contribution map, predicted / true labels
  interp_<dataset>.json                       indices, labels and agreement statistics

Grad-CAM: gradients of the predicted-class logit w.r.t. the last-stage feature map
(timm stages[3], 7x7 at 224 px), channel weights = spatially averaged gradients,
ReLU of the weighted sum, bilinearly upsampled.  For the FV model the gradient
flows through the differentiable Fisher layer and the classifier.

Token-contribution map (FV model): the un-normalised Fisher vector is a sum of
per-token statistics v_t (first- and second-order, Eqs. 8-10 of the paper); the
contribution of token t to the predicted logit is the first-order attribution
g . v_t with g = d logit / d FV_raw (gradient x input through the power / L2
normalisation and the classifier).  Stage-2 tokens (14x14) and the two
channel-split halves of each stage-3 token (7x7) are summed on a 14x14 grid.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from config import add_arguments, config_from_args, seed_everything
from datasets import load_dataset
from engine import predict
from models import FisherNet, load_backbone

LABELS = {
    'isic2018': ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC'],
    'covidct': ['COVID', 'NonCOVID'],
    'breastmnist': ['malignant', 'normal/benign'],
    'pneumoniamnist': ['normal', 'pneumonia'],
}


def label_names(dataset, n):
    if dataset in LABELS:
        return LABELS[dataset]
    try:
        from medmnist import INFO
        return [INFO[dataset]['label'][str(i)] for i in range(n)]
    except Exception:
        return [str(i) for i in range(n)]


# --------------------------------------------------------------------------
def gradcam_from(fmap, grad):
    w = grad.mean(dim=(2, 3), keepdim=True)                     # (N, C, 1, 1)
    cam = F.relu((w * fmap).sum(1, keepdim=True))               # (N, 1, h, w)
    cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return cam


def gap_logits_and_cam(net, x, target=None):
    feats = {}

    def hook(_, __, out):
        out.retain_grad()
        feats['s4'] = out
    h = net.stages[3].register_forward_hook(hook)
    logits = net(x)
    h.remove()
    cls = logits.argmax(1) if target is None else target
    score = logits.gather(1, cls[:, None]).sum()
    score.backward()
    cam = gradcam_from(feats['s4'].detach(), feats['s4'].grad.detach())
    return logits.detach(), cam, cls


def fv_forward_with_grad(model: FisherNet, x):
    """Differentiable version of FisherNet.local_features -> fisher -> classifier."""
    net = model.net
    h = net.stem(x)
    h = net.stages[0](h)
    h = net.stages[1](h)
    s3 = net.stages[2](h)
    s4 = net.stages[3](s3)
    s4.retain_grad()
    N = x.shape[0]
    D = s3.shape[1]
    tokens = torch.cat([s3.reshape(N, D, -1), s4.reshape(N, D, -1)], 2).swapaxes(1, 2)
    return s3, s4, tokens


def fisher_per_token(fisher, tokens):
    """Per-token un-normalised Fisher statistics v_t, shape (N, T, (2D+1)K); sum_t v_t = raw FV."""
    K = fisher.gmm.n_components
    N, T, D = tokens.shape
    w = fisher.w.to(torch.float).reshape(1, 1, K, 1)
    mu = fisher.mu.to(torch.float).reshape(1, 1, K, D)
    var = fisher.var.to(torch.float).reshape(1, 1, K, D)
    p = fisher.posteriors(tokens.reshape(-1, D)).to(torch.float).reshape(N, T, K, 1)
    xt = tokens.reshape(N, T, 1, D)
    v0 = (p - w) / torch.sqrt(w)                                        # (N, T, K, 1)
    v1 = p * (xt - mu) / (torch.sqrt(w) * torch.sqrt(var))              # (N, T, K, D)
    v2 = p * ((xt - mu) ** 2 / var - 1.0) / (np.sqrt(2) * torch.sqrt(w))
    return torch.cat((v0, v1, v2), 3).reshape(N, T, -1)


def normalise_fv(raw):
    z = torch.sign(raw) * torch.sqrt(torch.abs(raw) + 1e-12)
    return z / (torch.linalg.norm(z, dim=1, keepdim=True) + 1e-12)


def fv_logits_cam_tokens(model: FisherNet, x, grid3, grid4, target=None):
    model.net.zero_grad(set_to_none=True)
    s3, s4, tokens = fv_forward_with_grad(model, x)
    v = fisher_per_token(model.fisher_vector, tokens)                   # (N, T, dim)
    raw = v.sum(1).detach().requires_grad_(True)
    logits = model.net.head.classifier(normalise_fv(raw))
    cls = logits.argmax(1) if target is None else target
    score = logits.gather(1, cls[:, None]).sum()
    g = torch.autograd.grad(score, raw, retain_graph=False)[0]          # (N, dim)
    contrib = (g[:, None, :] * v.detach()).sum(-1)                      # (N, T)
    # Grad-CAM on s4 through the full differentiable path
    logits2 = model.net.head.classifier(normalise_fv(v.sum(1)))
    score2 = logits2.gather(1, cls[:, None]).sum()
    score2.backward()
    cam = gradcam_from(s4.detach(), s4.grad.detach())
    # token contributions -> 14x14 map
    N = x.shape[0]
    T3 = grid3[0] * grid3[1]
    T4 = grid4[0] * grid4[1]
    m3 = contrib[:, :T3].reshape(N, 1, *grid3)
    m4 = contrib[:, T3:T3 + T4].reshape(N, 1, *grid4) + contrib[:, T3 + T4:T3 + 2 * T4].reshape(N, 1, *grid4)
    m4 = F.interpolate(m4, size=grid3, mode='nearest')
    tmap = m3 + m4
    tmap = tmap / (tmap.abs().amax(dim=(2, 3), keepdim=True) + 1e-8)
    return logits.detach(), cam, tmap, cls


# --------------------------------------------------------------------------
def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def save_confusion(cm, names, path_csv, path_png, title):
    with open(path_csv, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['true\\pred'] + names)
        for i, row in enumerate(cm):
            wr.writerow([names[i]] + list(map(int, row)))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(1.2 + 0.6 * len(names), 1.0 + 0.6 * len(names)))
        ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=6,
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title, fontsize=8)
        fig.tight_layout(); fig.savefig(path_png, dpi=200); plt.close(fig)
    except Exception as e:
        print('confusion png skipped:', e, flush=True)


def to_display(x):
    img = (x * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
    return img[:, :, 0] if img.shape[2] == 1 else img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument('--n-examples', type=int, default=8)
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.num_workers = 0
    seed_everything(cfg.seed)
    fig_dir = os.path.join(cfg.results_dir, 'figures', cfg.dataset)
    os.makedirs(fig_dir, exist_ok=True)
    ds_data, ds_info = load_dataset(cfg, shuffle=False)
    task = ds_info['task']
    if task == 'multi-label, binary-class' or ds_info['n_dims'] == 3:
        raise SystemExit('interpretability figures are produced for 2D single-label datasets')
    names = label_names(cfg.dataset, ds_info['n_classes'])
    gap_model = load_backbone(cfg, ds_info).to(cfg.device).eval()
    fv_model = FisherNet(cfg, ds_info, load_classifier=True).to(cfg.device).eval()
    fv_model.net.eval()

    # ---- predictions + confusion matrices --------------------------------
    y_true, s_gap = predict(gap_model, ds_data['test'], task, cfg)
    _, s_fv = predict(fv_model, ds_data['test'], task, cfg)
    y_true = y_true.reshape(-1).astype(int)
    p_gap, p_fv = s_gap.argmax(1), s_fv.argmax(1)
    for head, p in [('gap', p_gap), ('fv', p_fv)]:
        cm = confusion(y_true, p, ds_info['n_classes'])
        save_confusion(cm, names, os.path.join(fig_dir, f'confusion_{cfg.dataset}_{head}.csv'),
                       os.path.join(fig_dir, f'confusion_{cfg.dataset}_{head}.png'), f'{cfg.dataset} {head} (test)')
    wrong_fv = np.where(p_fv != y_true)[0]
    wrong_gap = np.where(p_gap != y_true)[0]
    both = np.intersect1d(wrong_fv, wrong_gap)
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(wrong_fv, size=min(args.n_examples, len(wrong_fv)), replace=False) if len(wrong_fv) else np.array([], int)
    pick = np.sort(pick)
    stats = dict(dataset=cfg.dataset, n_test=int(len(y_true)), n_wrong_fv=int(len(wrong_fv)), n_wrong_gap=int(len(wrong_gap)),
                 n_wrong_both=int(len(both)), fv_right_gap_wrong=int(len(np.setdiff1d(wrong_gap, wrong_fv))),
                 gap_right_fv_wrong=int(len(np.setdiff1d(wrong_fv, wrong_gap))), examples=[])

    # ---- maps for the selected failures ----------------------------------
    test_ds = ds_data['test'].dataset
    imgs, maps_gap, maps_fv, tmaps = [], [], [], []
    for i in pick:
        x, y = test_ds[int(i)]
        x = x.unsqueeze(0).to(cfg.device)
        gap_model.zero_grad(set_to_none=True)
        lg, cam_g, cls_g = gap_logits_and_cam(gap_model, x)
        with torch.no_grad():
            s3 = fv_model.net.stages[2](fv_model.net.stages[1](fv_model.net.stages[0](fv_model.net.stem(x))))
            s4 = fv_model.net.stages[3](s3)
        grid3, grid4 = tuple(s3.shape[2:]), tuple(s4.shape[2:])
        lf, cam_f, tmap, cls_f = fv_logits_cam_tokens(fv_model, x, grid3, grid4)
        imgs.append(to_display(x[0].cpu()))
        size = x.shape[-2:]
        maps_gap.append(F.interpolate(cam_g, size=size, mode='bilinear', align_corners=False)[0, 0].cpu().numpy())
        maps_fv.append(F.interpolate(cam_f, size=size, mode='bilinear', align_corners=False)[0, 0].cpu().numpy())
        tmaps.append(F.interpolate(tmap, size=size, mode='bilinear', align_corners=False)[0, 0].cpu().numpy())
        stats['examples'].append(dict(index=int(i), true=int(y_true[i]), pred_fv=int(cls_f.item()), pred_gap=int(cls_g.item()),
                                      prob_fv=float(torch.softmax(lf, 1)[0, cls_f].item()), prob_gap=float(torch.softmax(lg, 1)[0, cls_g].item())))
    with open(os.path.join(cfg.results_dir, f'interp_{cfg.dataset}.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n = len(pick)
        if n:
            fig, axes = plt.subplots(n, 4, figsize=(8, 2.1 * n), squeeze=False)
            for r in range(n):
                e = stats['examples'][r]
                gray = imgs[r].ndim == 2
                for c, (title, m) in enumerate([('image', None), ('Grad-CAM GAP', maps_gap[r]), ('Grad-CAM FV', maps_fv[r]), ('FV token contribution', tmaps[r])]):
                    ax = axes[r, c]
                    ax.imshow(imgs[r], cmap='gray' if gray else None)
                    if m is not None:
                        ax.imshow(m, cmap='jet' if c < 3 else 'bwr', alpha=0.45, vmin=-1 if c == 3 else 0, vmax=1)
                    ax.set_xticks([]); ax.set_yticks([])
                    if r == 0:
                        ax.set_title(title, fontsize=8)
                axes[r, 0].set_ylabel(f"true {names[e['true']]}\nFV {names[e['pred_fv']]} ({e['prob_fv']:.2f})\nGAP {names[e['pred_gap']]} ({e['prob_gap']:.2f})", fontsize=6)
            fig.suptitle(f'{cfg.dataset}: test images misclassified by the FV model', fontsize=9)
            fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f'failures_{cfg.dataset}.png'), dpi=200); plt.close(fig)
    except Exception as e:
        print('failure figure skipped:', e, flush=True)
    print('RESULT ' + json.dumps({k: stats[k] for k in ['dataset', 'n_test', 'n_wrong_fv', 'n_wrong_gap', 'n_wrong_both', 'fv_right_gap_wrong', 'gap_right_fv_wrong']}), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
