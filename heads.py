"""Pooling heads for the E1/E3 ablation.

Token naming follows the EfficientViT-B2 blocks used by ``FisherNet``:
  * ``s3`` = output of ``net.stages[2]``: 14x14 tokens of width 192 (224 px input)
  * ``s4`` = output of ``net.stages[3]``:  7x7  tokens of width 384 (the last stage)

Heads (name -> descriptor dimension at 224 px):
  gap_s3      GAP over the last-stage tokens (384)            [= "stage-3" in the paper's numbering]
  gap_ms      per-stage GAP, concatenated (192 + 384 = 576)
  gem_ms      per-stage GeM (p = 3, ReLU'd tokens), concatenated (576)
  gap_ms_proj gap_ms through a FIXED random Gaussian projection to 6160 dims, L2-normalised
  fv          improved Fisher vector of the GCD-split tokens (6160), paper recipe
  fv_gap      fv concatenated with gap_ms (6736)
  attn_ms     one learned query per stage, softmax attention pooling, concatenated (576)   [trainable]
  netvlad     NetVLAD with K = 16 on the GCD-split tokens, intra-norm + L2 (3072)           [trainable]

Every head feeds the same classifier shape as the EfficientViT head:
  Linear(in, 2560, bias=False) -> LayerNorm -> Hardswish -> Dropout(0) -> Linear(2560, C).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

POOLED_HEADS = ['gap_s3', 'gap_ms', 'gem_ms', 'gap_ms_proj', 'fv', 'fv_gap']
TOKEN_HEADS = ['attn_ms', 'netvlad']
ALL_HEADS = POOLED_HEADS + TOKEN_HEADS
PROJ_DIM = 6160          # dimensionality control: same size as the Fisher vector
PROJ_SEED = 1234         # the projection is fixed, never trained


def split_tokens(s4: torch.Tensor) -> torch.Tensor:
    """(N, T, 384) -> (N, 2T, 192), reproducing ``FisherNet.local_features``.

    The original ``reshape(N, D, -1)`` on a (N, 384, T) map interleaves channels:
    the first T split tokens carry the even channels, the next T the odd ones.
    """
    return torch.cat([s4[:, :, 0::2], s4[:, :, 1::2]], dim=1)


def fv_tokens(s3: torch.Tensor, s4: torch.Tensor) -> torch.Tensor:
    """The 192-d token set the paper's GMM / Fisher vector is computed on (stages = 2)."""
    return torch.cat([s3, split_tokens(s4)], dim=1)


def gap(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.mean(1)


def gem(tokens: torch.Tensor, p: float = 3.0) -> torch.Tensor:
    return F.relu(tokens).clamp(min=1e-6).pow(p).mean(1).pow(1.0 / p)


def pooled_descriptors(s3, s4, fisher):
    """All training-free descriptors of a batch, as a dict of float32 tensors."""
    return dict(
        gap_s3=gap(s4),
        gap_ms=torch.cat([gap(s3), gap(s4)], 1),
        gem_ms=torch.cat([gem(s3), gem(s4)], 1),
        fv=fisher(fv_tokens(s3, s4)),
    )


class ClassifierMLP(nn.Sequential):
    def __init__(self, in_dim, n_classes, hidden=2560):
        super().__init__(
            nn.Linear(in_dim, hidden, bias=False),
            nn.LayerNorm(hidden),
            nn.Hardswish(),
            nn.Dropout(0.0),
            nn.Linear(hidden, n_classes),
        )


class RandomProjection(nn.Module):
    """Fixed Gaussian projection followed by L2 normalisation (not trained)."""

    def __init__(self, in_dim, out_dim=PROJ_DIM, seed=PROJ_SEED):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(in_dim, out_dim, generator=g) / math.sqrt(out_dim)
        self.register_buffer('w', w)

    def forward(self, x):
        return F.normalize(x @ self.w, dim=1)


class AttnPoolMS(nn.Module):
    """Single-query attention pooling per stage (key projection + learned query)."""

    def __init__(self, dims=(192, 384)):
        super().__init__()
        self.keys = nn.ModuleList([nn.Linear(d, d) for d in dims])
        self.queries = nn.ParameterList([nn.Parameter(torch.randn(d) / math.sqrt(d)) for d in dims])
        self.out_dim = sum(dims)

    def pool(self, x, key, q):
        logits = key(x) @ q / math.sqrt(q.numel())          # (N, T)
        a = torch.softmax(logits, dim=1).unsqueeze(-1)       # (N, T, 1)
        return (a * x).sum(1)

    def forward(self, s3, s4):
        return torch.cat([self.pool(s3, self.keys[0], self.queries[0]),
                          self.pool(s4, self.keys[1], self.queries[1])], 1)


class NetVLAD(nn.Module):
    """NetVLAD (Arandjelovic et al. 2016) over the GCD-split 192-d tokens.

    Centres are initialised from the GMM means and the soft-assignment layer from
    the corresponding isotropic-Gaussian posterior (W = c / s2, b = -|c|^2 / 2 s2
    with s2 = mean GMM variance); everything is then trained end-to-end.
    """

    def __init__(self, gmm_params=None, n_clusters=16, dim=192):
        super().__init__()
        if gmm_params is not None:
            c = torch.tensor(np.asarray(gmm_params['means']), dtype=torch.float32)
            s2 = float(np.asarray(gmm_params['covars']).mean())
        else:
            c = torch.randn(n_clusters, dim)
            s2 = 1.0
        self.centroids = nn.Parameter(c.clone())
        self.assign = nn.Linear(dim, c.shape[0])
        with torch.no_grad():
            self.assign.weight.copy_(c / s2)
            self.assign.bias.copy_(-(c ** 2).sum(1) / (2 * s2))
        self.out_dim = c.shape[0] * c.shape[1]

    def forward(self, s3, s4):
        x = fv_tokens(s3, s4)                                   # (N, T, d)
        a = torch.softmax(self.assign(x), dim=-1)               # (N, T, K)
        vlad = a.transpose(1, 2) @ x                            # (N, K, d)  sum_t a_tk x_t
        vlad = vlad - a.sum(1).unsqueeze(-1) * self.centroids   # minus c_k sum_t a_tk
        vlad = F.normalize(vlad, dim=2)                         # intra-normalisation
        return F.normalize(vlad.flatten(1), dim=1)


class HeadModel(nn.Module):
    """A pooling head plus the uniform classifier.

    Pooled heads take the cached descriptor (``forward(x)``); token heads take the
    cached token sets (``forward(s3, s4)``).
    """

    def __init__(self, head: str, n_classes: int, in_dim: int = None, gmm_params=None, dims=(192, 384),
                 proj_dim: int = None):
        super().__init__()
        self.head_name = head
        if head == 'gap_ms_proj':
            proj_dim = proj_dim or PROJ_DIM          # = the Fisher-vector dimension of the backbone
            self.pool = RandomProjection(in_dim, out_dim=proj_dim)
            clf_in = proj_dim
        elif head == 'attn_ms':
            self.pool = AttnPoolMS(dims)
            clf_in = self.pool.out_dim
        elif head == 'netvlad':
            self.pool = NetVLAD(gmm_params, dim=dims[0])
            clf_in = self.pool.out_dim
        else:
            self.pool = nn.Identity()
            clf_in = in_dim
        self.descriptor_dim = clf_in
        self.classifier = ClassifierMLP(clf_in, n_classes)

    def forward(self, *inputs):
        return self.classifier(self.pool(*inputs))

    @property
    def is_token_head(self):
        return self.head_name in TOKEN_HEADS
