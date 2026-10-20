"""Experiment configuration built from CLI arguments.

Replaces the module-level constants of the original ``variables.py`` so that
every run (dataset, seed, image size, number of stages, ...) is explicit and
different seeds never overwrite each other's artefacts.
"""
import argparse
import hashlib
import os
import random
import subprocess
from dataclasses import dataclass, field, asdict

import numpy
import torch

DATASETS_2D = [
    'breastmnist', 'retinamnist', 'pneumoniamnist', 'dermamnist', 'bloodmnist',
    'organsmnist', 'organcmnist', 'organamnist', 'chestmnist', 'pathmnist',
    'octmnist', 'tissuemnist',
]
DATASETS_3D = [
    'organmnist3d', 'nodulemnist3d', 'fracturemnist3d', 'adrenalmnist3d',
    'vesselmnist3d', 'synapsemnist3d',
]
DATASETS_REAL = ['isic2018', 'covidct']
DATASET_ALIASES = {'covid': 'covidct'}   # old key kept for existing artefacts / CLI habits


@dataclass
class Config:
    dataset: str
    seed: int = 0
    image_size: int = 224
    stages: int = 2
    kernels: int = 16
    max_samples: int = 5000
    net_epochs: int = 20
    clf_epochs: int = 20
    batch_size: int = 16
    sampling: str = 'entropy'          # entropy | random
    model: str = 'efficientvit_b2'
    repeat_axis: int = -1              # axis over which 2D weights are repeated for 3D
    lr_net: float = 1e-3
    lr_clf: float = 1e-4
    num_workers: int = 3
    root_dir: str = field(default_factory=lambda: os.path.join(os.environ['HOME'], 'data', 'models'))
    data_dir: str = field(default_factory=lambda: os.path.join(os.environ['HOME'], 'data', 'datasets'))
    results_dir: str = field(default_factory=lambda: os.path.join(os.environ['HOME'], 'data', 'results'))
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- derived paths -------------------------------------------------
    @property
    def run_dir(self):
        return os.path.join(self.root_dir, f'{self.model}_s{self.image_size}', self.dataset, f'seed{self.seed}')

    @property
    def backbone_path(self):
        return os.path.join(self.run_dir, 'backbone.pth')

    @property
    def backbone_meta_path(self):
        return os.path.join(self.run_dir, 'backbone_meta.json')

    @property
    def fv_dir(self):
        return os.path.join(self.run_dir, f'L{self.stages}_K{self.kernels}_n{self.max_samples}_{self.sampling}')

    @property
    def gmm_path(self):
        return os.path.join(self.fv_dir, 'gmm.npz')

    @property
    def gmm_meta_path(self):
        return os.path.join(self.fv_dir, 'gmm_meta.json')

    @property
    def classifier_path(self):
        return os.path.join(self.fv_dir, 'classifier.pth')

    @property
    def classifier_meta_path(self):
        return os.path.join(self.fv_dir, 'classifier_meta.json')

    @property
    def results_path(self):
        return os.path.join(self.results_dir, 'results.jsonl')

    @property
    def feature_dim(self):
        """Dimension ``d`` of the split local features (gcd of stage widths)."""
        return {1: 384, 2: 192, 3: 96}[self.stages]

    def make_dirs(self):
        for p in [self.run_dir, self.fv_dir, self.results_dir, self.data_dir]:
            os.makedirs(p, exist_ok=True)

    def as_dict(self):
        return asdict(self)


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument('-d', '--dataset', required=True, type=str)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--stages', type=int, default=2, choices=[1, 2, 3])
    parser.add_argument('-k', '--kernels', type=int, default=16)
    parser.add_argument('--max-samples', type=int, default=5000)
    parser.add_argument('--net-epochs', type=int, default=20)
    parser.add_argument('--clf-epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--sampling', type=str, default='entropy', choices=['entropy', 'random'])
    parser.add_argument('--model', type=str, default='efficientvit_b2')
    parser.add_argument('--repeat-axis', type=int, default=-1)
    parser.add_argument('--num-workers', type=int, default=3)
    parser.add_argument('--root-dir', type=str, default=None)
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--results-dir', type=str, default=None)
    return parser


def config_from_args(args) -> Config:
    kwargs = {k: v for k, v in vars(args).items() if v is not None and k in Config.__dataclass_fields__}
    kwargs['dataset'] = DATASET_ALIASES.get(kwargs['dataset'], kwargs['dataset'])
    cfg = Config(**kwargs)
    cfg.make_dirs()
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    numpy.random.seed(worker_seed)
    random.seed(worker_seed)


def code_version() -> str:
    """git commit if available, otherwise a hash of the python sources."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(['git', '-C', here, 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            dirty = subprocess.run(['git', '-C', here, 'status', '--porcelain'],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
            return out.stdout.strip() + ('-dirty' if dirty else '')
    except Exception:
        pass
    h = hashlib.sha1()
    for f in sorted(os.listdir(here)):
        if f.endswith('.py'):
            with open(os.path.join(here, f), 'rb') as fh:
                h.update(fh.read())
    return 'src-' + h.hexdigest()[:10]
