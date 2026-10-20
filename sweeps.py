"""Building blocks for the GMM / Fisher-vector sweeps (E4, E5, E5b, E8).

Everything works on the frozen-backbone token caches written by ``features.py``
(``<split>_s3.npy`` = tokens of ``net.stages[2]`` (192-d), ``<split>_s4.npy`` =
tokens of the last stage ``net.stages[3]`` (384-d)), so no backbone pass is needed.

Fusion variants (how the two stages are turned into GMM/FV token sets):
  gcd_split             paper: s4 split into 2 x 192-d tokens (interleaved channels), concat with s3
  stage3_only           last stage only (384-d tokens), i.e. stages = 1 in the paper's notation
  downsample_to_min     s4 384 -> 192 by averaging adjacent channel pairs, concat with s3 (prior work's choice)
  zero_pad_to_max       s3 192 -> 384 by zero padding, concat with s4 (single GMM on 384-d)
  per_stage_gmm         one GMM per stage on its native width, Fisher vectors concatenated
  channel_shuffle_split fixed random permutation of the s4 channels before the GCD split
Sampling strategies for the GMM training subset (n images out of the training set):
  entropy_top           paper: highest brightness entropy first
  entropy_bottom        lowest entropy first
  random                seeded uniform sample
  class_stratified_random  seeded sample with per-class proportional allocation
"""
import json
import os
import resource
import time

import numpy as np
import torch
from sklearn.mixture import GaussianMixture

from datasets import image_entropy, load_dataset
from heads import split_tokens
from models import FisherLayer

FUSIONS = ['gcd_split', 'stage3_only', 'downsample_to_min', 'zero_pad_to_max', 'per_stage_gmm', 'channel_shuffle_split']
SAMPLINGS = ['entropy_top', 'entropy_bottom', 'random', 'class_stratified_random']
SHUFFLE_SEED = 4321


# --------------------------------------------------------------------------
# fusion
# --------------------------------------------------------------------------
def _perm(dim):
    g = torch.Generator().manual_seed(SHUFFLE_SEED)
    return torch.randperm(dim, generator=g)


def fusion_token_sets(fusion: str, s3: torch.Tensor, s4: torch.Tensor):
    """Return the list of token sets (one per GMM) for a batch: each (N, T, d)."""
    if fusion == 'gcd_split':
        return [torch.cat([s3, split_tokens(s4)], 1)]
    if fusion == 'stage3_only':
        return [s4]
    if fusion == 'downsample_to_min':
        s4d = s4.reshape(s4.shape[0], s4.shape[1], s4.shape[2] // 2, 2).mean(-1)
        return [torch.cat([s3, s4d], 1)]
    if fusion == 'zero_pad_to_max':
        pad = torch.zeros(s3.shape[0], s3.shape[1], s4.shape[2] - s3.shape[2], dtype=s3.dtype, device=s3.device)
        return [torch.cat([torch.cat([s3, pad], 2), s4], 1)]
    if fusion == 'per_stage_gmm':
        return [s3, s4]
    if fusion == 'channel_shuffle_split':
        perm = _perm(s4.shape[2]).to(s4.device)
        return [torch.cat([s3, split_tokens(s4[:, :, perm])], 1)]
    raise ValueError(fusion)


def fusion_dims(fusion: str, d3: int, d4: int):
    return {'gcd_split': [d3], 'stage3_only': [d4], 'downsample_to_min': [d3], 'zero_pad_to_max': [d4],
            'per_stage_gmm': [d3, d4], 'channel_shuffle_split': [d3]}[fusion]


# --------------------------------------------------------------------------
# training-set entropies (cached per dataset, order = loader order = cache order)
# --------------------------------------------------------------------------
def train_entropies(cfg, cache_dir: str) -> np.ndarray:
    path = os.path.join(cache_dir, 'train_entropy.npy')
    if os.path.exists(path):
        return np.load(path)
    ds_data, _ = load_dataset(cfg, shuffle=False)
    scores = []
    for x, _ in ds_data['train']:
        scores.extend(image_entropy(x).tolist())
    arr = np.asarray(scores, dtype=np.float64)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, arr)
    return arr


def select_images(sampling: str, n: int, entropies: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    n_total = len(entropies)
    n = min(n, n_total)
    if sampling == 'entropy_top':
        return np.argsort(entropies, kind='stable')[::-1][:n]
    if sampling == 'entropy_bottom':
        return np.argsort(entropies, kind='stable')[:n]
    rng = np.random.default_rng(seed)
    if sampling == 'random':
        return rng.permutation(n_total)[:n]
    if sampling == 'class_stratified_random':
        y = labels.reshape(len(labels), -1)
        y = y[:, 0] if y.shape[1] == 1 else y.argmax(1)      # multi-label: dominant label
        classes, counts = np.unique(y, return_counts=True)
        alloc = np.floor(counts / n_total * n).astype(int)
        # distribute the remainder to the largest fractional parts
        frac = counts / n_total * n - alloc
        for c in np.argsort(frac)[::-1][: n - alloc.sum()]:
            alloc[c] += 1
        idx = []
        for c, a in zip(classes, alloc):
            members = np.flatnonzero(y == c)
            idx.extend(rng.permutation(members)[:a].tolist())
        return np.asarray(sorted(idx))
    raise ValueError(sampling)


# --------------------------------------------------------------------------
# GMM fitting on the cached tokens
# --------------------------------------------------------------------------
def gather_tokens(fusion: str, s3_mm, s4_mm, idx: np.ndarray):
    """Token sets (numpy float32, flattened over images) for the selected image indices."""
    idx = np.sort(np.asarray(idx))
    s3 = torch.from_numpy(np.ascontiguousarray(s3_mm[idx])).float()
    s4 = torch.from_numpy(np.ascontiguousarray(s4_mm[idx])).float()
    sets = fusion_token_sets(fusion, s3, s4)
    return [t.reshape(-1, t.shape[-1]).numpy() for t in sets]


def fit_gmm_tokens(x: np.ndarray, K: int, seed: int, max_iter: int = 100):
    """Diagonal GMM with the paper's regulariser; returns (params dict, info dict)."""
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    t0 = time.perf_counter()
    gmm = GaussianMixture(n_components=K, covariance_type='diag', random_state=seed, max_iter=max_iter,
                          reg_covar=1e-4 * x.std(axis=1).max()).fit(x)
    fit_s = time.perf_counter() - t0
    p = gmm._get_parameters()
    params = dict(weights=p[0], means=p[1], covars=p[2], precision=p[3])
    info = dict(gmm_fit_s=fit_s, gmm_iters=int(gmm.n_iter_), gmm_converged=bool(gmm.converged_),
                gmm_lower_bound=float(gmm.lower_bound_), gmm_n_tokens=int(x.shape[0]), gmm_dim=int(x.shape[1]),
                gmm_tokens_mb=float(x.nbytes / 2 ** 20),
                gmm_peak_rss_mb=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                gmm_rss_before_mb=rss0)
    return params, info


def gmm_from_params(params) -> GaussianMixture:
    g = GaussianMixture(len(params['weights']), covariance_type='diag')
    g._set_parameters((params['weights'], params['means'], params['covars'], params['precision']))
    return g


def save_params(path, params_list, info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {}
    for i, p in enumerate(params_list):
        for k, v in p.items():
            arrays[f'{k}{i}'] = v
    np.savez_compressed(path, n_gmms=len(params_list), **arrays)
    with open(path.replace('.npz', '_meta.json'), 'w') as f:
        json.dump(info, f, indent=1)


def load_params(path):
    z = np.load(path)
    n = int(z['n_gmms'])
    params = [dict(weights=z[f'weights{i}'], means=z[f'means{i}'], covars=z[f'covars{i}'], precision=z[f'precision{i}'])
              for i in range(n)]
    meta_path = path.replace('.npz', '_meta.json')
    info = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return params, info


def fit_fusion_gmms(fusion, s3_mm, s4_mm, idx, K, seed):
    """One GMM per token set of the fusion; info aggregates the fits."""
    sets = gather_tokens(fusion, s3_mm, s4_mm, idx)
    params_list, infos = [], []
    for x in sets:
        p, i = fit_gmm_tokens(x, K, seed)
        params_list.append(p)
        infos.append(i)
    info = dict(infos[0])
    if len(infos) > 1:
        info['gmm_fit_s'] = sum(i['gmm_fit_s'] for i in infos)
        info['gmm_n_tokens'] = sum(i['gmm_n_tokens'] for i in infos)
        info['gmm_dim'] = [i['gmm_dim'] for i in infos]
        info['gmm_iters'] = [i['gmm_iters'] for i in infos]
        info['gmm_converged'] = all(i['gmm_converged'] for i in infos)
        info['gmm_tokens_mb'] = sum(i['gmm_tokens_mb'] for i in infos)
        info['gmm_peak_rss_mb'] = max(i['gmm_peak_rss_mb'] for i in infos)
    info['n_gmm_images'] = int(len(idx))
    return params_list, info


# --------------------------------------------------------------------------
# Fisher-vector encoding of a whole split from the token cache
# --------------------------------------------------------------------------
@torch.no_grad()
def encode_split(fusion, params_list, s3_mm, s4_mm, device, chunk=256):
    layers = [FisherLayer(p).to(device) for p in params_list]
    out = []
    t0 = time.perf_counter()
    n = s3_mm.shape[0]
    for i in range(0, n, chunk):
        s3 = torch.from_numpy(np.ascontiguousarray(s3_mm[i:i + chunk])).float().to(device)
        s4 = torch.from_numpy(np.ascontiguousarray(s4_mm[i:i + chunk])).float().to(device)
        sets = fusion_token_sets(fusion, s3, s4)
        fv = torch.cat([layer(t) for layer, t in zip(layers, sets)], 1)
        out.append(fv.cpu())
    if device == 'cuda':
        torch.cuda.synchronize()
    return torch.cat(out, 0), time.perf_counter() - t0


# --------------------------------------------------------------------------
# Monte-Carlo KL divergence D(p || q) between two GMMs
# --------------------------------------------------------------------------
def kl_mc(p_params, q_params, n_samples=200_000, seed=0):
    p = gmm_from_params(p_params)
    q = gmm_from_params(q_params)
    p.random_state = seed
    t0 = time.perf_counter()
    x, _ = p.sample(n_samples)
    kl = float(np.mean(p.score_samples(x) - q.score_samples(x)))
    return kl, time.perf_counter() - t0


# --------------------------------------------------------------------------
# E5b: image entropy vs token-set statistics
# --------------------------------------------------------------------------
def entropy_correlations(entropies, s3_mm, s4_mm, params, chunk=256, resp_threshold=0.1):
    """Spearman rho between the image entropy and three per-image statistics of its
    GCD-split tokens: trace of the token covariance, mean token log-likelihood under
    the full-data GMM, number of components with mean responsibility > threshold."""
    from scipy.stats import spearmanr
    g = gmm_from_params(params)
    n = s3_mm.shape[0]
    trace, loglik, ncomp = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(0, n, chunk):
        s3 = torch.from_numpy(np.ascontiguousarray(s3_mm[i:i + chunk])).float()
        s4 = torch.from_numpy(np.ascontiguousarray(s4_mm[i:i + chunk])).float()
        t = fusion_token_sets('gcd_split', s3, s4)[0].numpy()        # (b, T, d)
        b, T, d = t.shape
        trace[i:i + b] = t.var(axis=1, ddof=1).sum(axis=1)
        flat = t.reshape(-1, d)
        loglik[i:i + b] = g.score_samples(flat).reshape(b, T).mean(1)
        resp = g.predict_proba(flat).reshape(b, T, -1).mean(1)
        ncomp[i:i + b] = (resp > resp_threshold).sum(1)
    out = {}
    for name, v in [('cov_trace', trace), ('mean_loglik', loglik), ('n_active_components', ncomp)]:
        rho, pval = spearmanr(entropies, v)
        out[name] = dict(spearman_rho=float(rho), p=float(pval), mean=float(v.mean()), std=float(v.std()))
    out['entropy'] = dict(mean=float(entropies.mean()), std=float(entropies.std()), n=int(n))
    return out
