"""Multi-stage token extraction for any pyramid backbone + the GCD split.

EfficientViT-B2 (timm ``efficientvit_b2``), 224 px input:
  stage index (timm) | width | tokens | attention?
  stages[0]          |  48   | 56x56  | no  (MBConv only)
  stages[1]          |  96   | 28x28  | no  (MBConv only)
  stages[2]          | 192   | 14x14  | yes (LiteMLA)
  stages[3]          | 384   |  7x7   | yes (LiteMLA)
The paper's default (``stages = 2``) uses stages[2] + stages[3]; its 3-stage
variant adds stages[1].  Token sets used by the transformer-component ablation
(E6a):
  attn_only  = stages[2] + stages[3]            (paper default, GCD 192)
  conv_s1    = stages[1]                        (96-d, before any attention)
  conv_s01   = stages[0] + stages[1]            (GCD 48; 2D datasets only)
  all_stages = stages[1] + stages[2] + stages[3] (paper's 3-stage config, GCD 96)

Other backbones are driven through timm ``features_only`` with
``out_indices=(-2, -1)`` = the last two pyramid stages:
  maxvit_tiny_tf_224.in1k        256 @ 14x14, 512 @ 7x7   (GCD 256)
  efficientformer_l1.snap_dist_in1k  224 @ 14x14, 448 @ 7x7 (GCD 224)
Neither can be converted to 3D cleanly (window/grid attention and pooling
meta-blocks assume 2D), so they are used on 2D datasets only.
"""
import math
from functools import reduce

import timm
import torch
from torch import nn

from config import Config

EFFICIENTVIT = 'efficientvit'
TOKEN_SETS = {
    'attn_only': [2, 3],
    'conv_s1': [1],
    'conv_s01': [0, 1],
    'all_stages': [1, 2, 3],
}


def is_efficientvit(model_name: str) -> bool:
    return model_name.startswith(EFFICIENTVIT)


def to_tokens(fmap: torch.Tensor) -> torch.Tensor:
    """(N, C, *spatial) -> (N, T, C)."""
    N, C = fmap.shape[:2]
    return fmap.reshape(N, C, -1).transpose(1, 2).contiguous()


def split_to_dim(tokens: torch.Tensor, d: int) -> torch.Tensor:
    """(N, T, C) with C = c*d -> (N, c*T, d), channel-interleaved exactly like
    ``FisherNet.local_features`` (reshape(N, C, -1) on a channel-first map:
    chunk j carries channels j, j+c, j+2c, ...)."""
    N, T, C = tokens.shape
    c = C // d
    assert c * d == C, (C, d)
    return torch.cat([tokens[:, :, j::c] for j in range(c)], dim=1)


def gcd_split_concat(token_list):
    """List of (N, T_i, C_i) -> (N, sum_i (C_i/d) T_i, d) with d = gcd(C_i)."""
    dims = [t.shape[2] for t in token_list]
    d = reduce(math.gcd, dims)
    return torch.cat([split_to_dim(t, d) for t in token_list], dim=1), d


class EfficientViTStages(nn.Module):
    """Returns the tokens of every requested stage index of an EfficientViT net."""

    def __init__(self, net, indices):
        super().__init__()
        self.net = net.eval()
        self.indices = sorted(indices)

    @torch.no_grad()
    def forward(self, x):
        out = {}
        x = self.net.stem(x)
        for i in range(4):
            x = self.net.stages[i](x)
            if i in self.indices:
                out[i] = to_tokens(x)
            if i >= max(self.indices):
                break
        return [out[i] for i in self.indices]


class TimmLastTwoStages(nn.Module):
    """timm ``features_only`` backbone -> tokens of its last two pyramid stages."""

    def __init__(self, model_name, in_chans, pretrained):
        super().__init__()
        self.net = timm.create_model(model_name, pretrained=pretrained, features_only=True,
                                     out_indices=(-2, -1), in_chans=in_chans).eval()
        self.channels = list(self.net.feature_info.channels())

    @torch.no_grad()
    def forward(self, x):
        return [to_tokens(f) for f in self.net(x)]


def backbone_tokens_model(cfg: Config, ds_info, regime: str, indices=(2, 3)):
    """Token extractor for ``cfg.model``.  Regime A (fine-tuned checkpoint) exists only
    for EfficientViT; other backbones are frozen ImageNet weights (regime B)."""
    if is_efficientvit(cfg.model):
        from features import backbone_for_regime
        net = backbone_for_regime(cfg, ds_info, regime)
        return EfficientViTStages(net, indices)
    if regime != 'B':
        raise ValueError(f'{cfg.model}: only the frozen regime B is supported')
    if ds_info['n_dims'] == 3:
        raise ValueError(f'{cfg.model}: 3D inputs not supported')
    return TimmLastTwoStages(cfg.model, ds_info['n_channels'], pretrained=True)
