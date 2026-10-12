"""Backbone creation, Fisher Vector layer and the FV-headed network."""
import os

import numpy
import timm
import torch
from sklearn.mixture import GaussianMixture
from torch import nn

from config import Config
from converter import convert_model_to_3d


def create_backbone(cfg: Config, ds_info, pretrained: bool):
    """EfficientViT backbone with the dataset's channel count and class count.

    For 3D datasets, 2D convolutions are replaced by 3D ones and the 2D weights
    (pre-trained or random) are repeated over ``cfg.repeat_axis``.
    """
    model = timm.create_model(cfg.model, pretrained=pretrained,
                              num_classes=ds_info['n_classes'], in_chans=ds_info['n_channels'])
    if ds_info['n_dims'] == 3:
        model = convert_model_to_3d(model, cfg.repeat_axis)
    return model


def load_backbone(cfg: Config, ds_info):
    model = create_backbone(cfg, ds_info, pretrained=False)
    params = torch.load(cfg.backbone_path, map_location='cpu', weights_only=True)
    model.load_state_dict(params, strict=True)
    return model


class FisherLayer(nn.Module):
    """Improved Fisher Vector (power + L2 normalised) over a diagonal GMM."""

    def __init__(self, params):
        super().__init__()
        self.gmm = GaussianMixture(len(params['weights']), covariance_type='diag')
        self.gmm._set_parameters(
            (params['weights'], params['means'], params['covars'], params['precision'])
        )
        self.register_buffer('w', torch.tensor(self.gmm.weights_, dtype=torch.float64))
        self.register_buffer('mu', torch.tensor(self.gmm.means_, dtype=torch.float64))
        self.register_buffer('var', torch.tensor(self.gmm.covariances_, dtype=torch.float64))

    def output_dim(self, dim):
        return (2 * dim + 1) * self.gmm.n_components


    def posteriors(self, x):
        """gamma_k(x_t) for x of shape (M, D): diagonal-Gaussian log-densities + softmax.

        Numerically equivalent to ``sklearn.GaussianMixture.predict_proba``
        (computed in float64) but runs on the same device as ``x``.
        """
        x = x.to(torch.float64)
        D = x.shape[-1]
        prec = 1.0 / self.var                                            # (K, D)
        log_det = torch.log(self.var).sum(1)                             # (K,)
        # sum_d (x_d - mu_kd)^2 / var_kd  = x^2.prec - 2 x.(mu*prec) + (mu^2*prec).sum
        quad = (x ** 2) @ prec.T - 2 * x @ (self.mu * prec).T + ((self.mu ** 2) * prec).sum(1)
        log_prob = -0.5 * (D * numpy.log(2 * numpy.pi) + log_det + quad) + torch.log(self.w)
        return torch.softmax(log_prob, dim=1)

    def forward(self, x):
        device = x.device
        K = self.gmm.n_components
        N, T, D = x.shape

        weights = self.w.to(torch.float)
        means = self.mu.reshape(1, K, D).to(torch.float)
        covars = self.var.reshape(1, K, D).to(torch.float)
        # posteriors gamma_k(x_t)
        p = self.posteriors(x.reshape(-1, D)).to(torch.float).reshape(N, T, K, 1)
        # statistics
        x = x.reshape(N, T, 1, D)
        s0 = p.sum(axis=1).reshape(N, K, 1)
        p = p * x
        s1 = p.sum(axis=1)
        p = p * x
        s2 = p.sum(axis=1)
        # Fisher Vector signature
        weights = weights.reshape(1, -1, 1)
        v0 = (s0 - T * weights)
        weights = torch.sqrt(weights)
        v0 = v0 / weights
        v1 = (s1 - means * s0) / (weights * torch.sqrt(covars))
        v2 = (s2 - 2 * means * s1 + (means ** 2 - covars) * s0) / (numpy.sqrt(2) * weights * covars)
        x = torch.cat((v0, v1, v2), 2).reshape(N, -1)
        x = torch.sign(x) * torch.sqrt(torch.abs(x))          # power normalisation
        x = x / torch.linalg.norm(x, axis=1).reshape(-1, 1)   # L2 normalisation
        return x.float()


class FisherNet(nn.Module):
    """Fine-tuned backbone -> multi-stage local features -> FV -> MLP classifier.

    ``stages`` selects how many of the last stages feed the encoding (1..3).
    Local features from stage i (width d_i) are split into d_i/d chunks of
    dimension d = gcd of the widths (384, 192 or 96 for EfficientViT-B2).
    """

    def __init__(self, cfg: Config, ds_info, features_only=False, load_classifier=False):
        super().__init__()
        self.stages = cfg.stages
        self.net = load_backbone(cfg, ds_info)
        self.net.eval()
        if features_only:
            self.fisher_vector = nn.Identity()
            self.net.head.classifier = nn.Identity()
        else:
            params = numpy.load(cfg.gmm_path)
            self.fisher_vector = FisherLayer(params)
            in_shape = self.fisher_vector.output_dim(cfg.feature_dim)
            out_shape = self.net.head.classifier[0].out_features
            bias = self.net.head.classifier[0].bias is not None
            self.net.head.classifier[0] = nn.Linear(in_shape, out_shape, bias)
            if load_classifier:
                params = torch.load(cfg.classifier_path, map_location='cpu', weights_only=True)
                self.net.head.classifier.load_state_dict(params, strict=True)

    def local_features(self, x):
        x = self.net.stem(x)
        x = self.net.stages[0](x)
        x = self.net.stages[1](x)
        s2 = x
        s3 = self.net.stages[2](s2)
        s4 = self.net.stages[3](s3)
        N = x.shape[0]
        if self.stages == 1:
            feats, D = [s4], s4.shape[1]
        elif self.stages == 2:
            feats, D = [s3, s4], s3.shape[1]
        else:
            feats, D = [s2, s3, s4], s2.shape[1]
        x = torch.cat([f.reshape(N, D, -1) for f in feats], 2)
        return x.swapaxes(1, 2)

    @torch.no_grad()
    def encode(self, x):
        """Fisher vector of a batch of images (backbone + GMM are frozen)."""
        return self.fisher_vector(self.local_features(x))

    def forward(self, x):
        return self.net.head.classifier(self.encode(x))

    @property
    def head(self):
        return self.net.head.classifier

    def state_dict(self):
        return self.net.head.classifier.state_dict()

    def train(self, mode=True):
        self.net.head.classifier.train(mode)
        return self

    def eval(self):
        self.net.eval()
        self.fisher_vector.eval()
        return self

    def parameters(self):
        return self.net.head.classifier.parameters()


def count_params(module):
    return int(sum(p.numel() for p in module.parameters()))


def fit_gmm(x: numpy.ndarray, cfg: Config):
    """Fit a diagonal GMM with the paper's regularisation and save it."""
    gmm = GaussianMixture(
        n_components=cfg.kernels,
        covariance_type='diag',
        random_state=cfg.seed,
        reg_covar=1e-4 * x.std(axis=1).max(),
    ).fit(x)
    params = gmm._get_parameters()
    os.makedirs(os.path.dirname(cfg.gmm_path), exist_ok=True)
    numpy.savez_compressed(cfg.gmm_path, weights=params[0], means=params[1],
                           covars=params[2], precision=params[3])
    return gmm
