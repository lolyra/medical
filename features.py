"""Frozen-backbone feature caches for the pooling-head ablation.

For a (dataset, regime) pair the backbone is run once per split and we store
  * tier 1 only: the raw token sets ``<split>_s3.npy`` (N, T3, 192) and
    ``<split>_s4.npy`` (N, T4, 384) as float16 (``np.lib.format`` arrays, loadable
    with ``mmap_mode='r'``);
  * always: ``<split>_pooled.npz`` with the training-free descriptors
    gap_s3, gap_ms, gem_ms, fv (float32) and the labels ``y``.
Regimes:
  A = the seed-0 fine-tuned backbone of the E0 run (``cfg.backbone_path``);
  B = ImageNet-pretrained timm weights, never fine-tuned (1-channel inputs use
      the summed first-layer weights, 3D volumes the inflated weights, exactly as
      ``create_backbone`` does).
The GMM for regime A is the E0 one (fitted on fine-tuned features); regime B
fits its own GMM on the pretrained features of the same entropy-sampled subset.
"""
import json
import os
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from config import Config
from datasets import load_dataset, load_gmm_subset
from backbones import TimmLastTwoStages, is_efficientvit
from heads import fv_tokens, pooled_descriptors
from models import FisherLayer, create_backbone, fit_gmm, load_backbone

REGIMES = ['A', 'B']


class TokenExtractor(nn.Module):
    """Backbone -> (s3 tokens (N, T3, 192), s4 tokens (N, T4, 384))."""

    def __init__(self, net):
        super().__init__()
        self.net = net.eval()

    @torch.no_grad()
    def forward(self, x):
        x = self.net.stem(x)
        x = self.net.stages[0](x)
        x = self.net.stages[1](x)
        s3 = self.net.stages[2](x)
        s4 = self.net.stages[3](s3)
        N = x.shape[0]
        return (s3.reshape(N, s3.shape[1], -1).transpose(1, 2).contiguous(),
                s4.reshape(N, s4.shape[1], -1).transpose(1, 2).contiguous())


def backbone_for_regime(cfg: Config, ds_info, regime: str):
    if regime == 'A':
        return load_backbone(cfg, ds_info)
    if regime == 'B':
        return create_backbone(cfg, ds_info, pretrained=True)
    raise ValueError(regime)


class TimmPairExtractor(nn.Module):
    """Other pyramid backbones (frozen ImageNet weights): last two stages as (s3, s4)."""

    def __init__(self, cfg: Config, ds_info):
        super().__init__()
        if ds_info['n_dims'] == 3:
            raise ValueError(f'{cfg.model}: 3D inputs are not supported (2D datasets only)')
        self.inner = TimmLastTwoStages(cfg.model, ds_info['n_channels'], pretrained=True)

    @torch.no_grad()
    def forward(self, x):
        s3, s4 = self.inner(x)
        return s3, s4


def make_token_extractor(cfg: Config, ds_info, regime: str):
    if is_efficientvit(cfg.model):
        return TokenExtractor(backbone_for_regime(cfg, ds_info, regime))
    if regime != 'B':
        raise ValueError(f'{cfg.model}: only the frozen regime B exists for non-EfficientViT backbones')
    return TimmPairExtractor(cfg, ds_info)


def feature_dir(cfg: Config, regime: str) -> str:
    return os.path.normpath(os.path.join(cfg.root_dir, '..', 'features',
                                         f'{cfg.model}_s{cfg.image_size}', cfg.dataset, regime))


def gmm_path_for_regime(cfg: Config, regime: str) -> str:
    if regime == 'A':
        return cfg.gmm_path
    return os.path.join(feature_dir(cfg, regime), f'gmm_K{cfg.kernels}_n{cfg.max_samples}_{cfg.sampling}.npz')


def ensure_gmm(cfg: Config, ds_info, regime: str, extractor: TokenExtractor):
    """Return (gmm_path, meta).  Fits the GMM on the sub-sampled training set if missing."""
    path = gmm_path_for_regime(cfg, regime)
    meta_path = path.replace('.npz', '_meta.json')
    if os.path.exists(path):
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        return path, meta
    subset, sub_info = load_gmm_subset(cfg)
    t0 = time.perf_counter()
    feats = []
    for inputs, _ in tqdm(subset, desc=f'gmm-extract-{regime}', ascii=' >=', mininterval=5, leave=False):
        s3, s4 = extractor(inputs.to(cfg.device, non_blocking=True))
        feats.append(fv_tokens(s3, s4).cpu())
    x = torch.cat(feats, 0).numpy()
    extract_s = time.perf_counter() - t0
    x = x.reshape(-1, x.shape[-1])
    print(f'[{regime}] GMM training tokens: {x.shape}', flush=True)
    t0 = time.perf_counter()
    if regime == 'A':
        fit_gmm(x, cfg)                      # saves to cfg.gmm_path (same recipe as E0)
    else:
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(n_components=cfg.kernels, covariance_type='diag', random_state=cfg.seed,
                              reg_covar=1e-4 * x.std(axis=1).max()).fit(x)
        params = gmm._get_parameters()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, weights=params[0], means=params[1], covars=params[2], precision=params[3])
    gmm_s = time.perf_counter() - t0
    meta = dict(feature_extract_s=extract_s, gmm_fit_s=gmm_s, gmm_n_tokens=int(x.shape[0]),
                gmm_dim=int(x.shape[1]), gmm_n_images=int(sub_info['n_gmm_samples']))
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=1)
    return path, meta


def extract_features(cfg: Config, ds_info, ds_data, regime: str, store_tokens: bool):
    """Build the caches for every split unless ``done.json`` already exists."""
    fdir = feature_dir(cfg, regime)
    done = os.path.join(fdir, 'done.json')
    if os.path.exists(done):
        info = json.load(open(done))
        if info.get('tokens', False) or not store_tokens:
            return info
    os.makedirs(fdir, exist_ok=True)
    extractor = make_token_extractor(cfg, ds_info, regime).to(cfg.device)
    net = extractor
    gmm_file, gmm_meta = ensure_gmm(cfg, ds_info, regime, extractor)
    fisher = FisherLayer(np.load(gmm_file)).to(cfg.device)
    t0 = time.perf_counter()
    shapes = {}
    for split in ['train', 'val', 'test']:
        loader = ds_data[split]
        n = len(loader.dataset)
        pooled = {k: [] for k in ['gap_s3', 'gap_ms', 'gem_ms', 'fv']}
        ys = []
        mm3 = mm4 = None
        i = 0
        for inputs, targets in tqdm(loader, desc=f'extract-{regime}-{split}', ascii=' >=', mininterval=5, leave=False):
            s3, s4 = extractor(inputs.to(cfg.device, non_blocking=True))
            if store_tokens:
                if mm3 is None:
                    mm3 = np.lib.format.open_memmap(os.path.join(fdir, f'{split}_s3.npy.tmp'), mode='w+',
                                                    dtype=np.float16, shape=(n,) + tuple(s3.shape[1:]))
                    mm4 = np.lib.format.open_memmap(os.path.join(fdir, f'{split}_s4.npy.tmp'), mode='w+',
                                                    dtype=np.float16, shape=(n,) + tuple(s4.shape[1:]))
                b = s3.shape[0]
                mm3[i:i + b] = s3.to(torch.float16).cpu().numpy()
                mm4[i:i + b] = s4.to(torch.float16).cpu().numpy()
                i += b
            d = pooled_descriptors(s3, s4, fisher)
            for k in pooled:
                pooled[k].append(d[k].float().cpu())
            ys.append(targets)
        arrays = {k: torch.cat(v, 0).numpy().astype(np.float32) for k, v in pooled.items()}
        arrays['y'] = torch.cat(ys, 0).numpy()
        np.savez(os.path.join(fdir, f'{split}_pooled.npz.tmp.npz'), **arrays)
        os.replace(os.path.join(fdir, f'{split}_pooled.npz.tmp.npz'), os.path.join(fdir, f'{split}_pooled.npz'))
        if store_tokens:
            mm3.flush(); mm4.flush()
            del mm3, mm4
            os.replace(os.path.join(fdir, f'{split}_s3.npy.tmp'), os.path.join(fdir, f'{split}_s3.npy'))
            os.replace(os.path.join(fdir, f'{split}_s4.npy.tmp'), os.path.join(fdir, f'{split}_s4.npy'))
        shapes[split] = dict(n=n, s3=list(s3.shape[1:]), s4=list(s4.shape[1:]), fv=int(arrays['fv'].shape[1]))
    info = dict(regime=regime, tokens=store_tokens, feature_extract_s=time.perf_counter() - t0,
                gmm=gmm_file, gmm_meta=gmm_meta, shapes=shapes,
                peak_gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if cfg.device == 'cuda' else None)
    with open(done, 'w') as f:
        json.dump(info, f, indent=1)
    del extractor, net, fisher
    if cfg.device == 'cuda':
        torch.cuda.empty_cache()
    return info


def load_pooled(cfg: Config, regime: str, split: str):
    z = np.load(os.path.join(feature_dir(cfg, regime), f'{split}_pooled.npz'))
    return {k: z[k] for k in z.files}


def load_tokens(cfg: Config, regime: str, split: str, in_memory: bool = True):
    fdir = feature_dir(cfg, regime)
    mode = None if in_memory else 'r'
    return (np.load(os.path.join(fdir, f'{split}_s3.npy'), mmap_mode=mode),
            np.load(os.path.join(fdir, f'{split}_s4.npy'), mmap_mode=mode))
