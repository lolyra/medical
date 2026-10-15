"""Dataset loading for MedMNIST (2D/3D), ISIC2018 (official Task 3 splits) and
Clean-CC-CCII.  All loaders return ``(ds_data, ds_info)`` where ``ds_data`` maps
``train``/``val``/``test`` to DataLoaders.
"""
import csv
import os

import numpy as np
import PIL
import torch
from PIL import Image
from scipy.stats import entropy
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

import medmnist
from medmnist import INFO

from config import Config, seed_worker

ISIC_CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']

# Optional test-time corruption (run_robust.py): a callable applied to the float
# [0, 1] image tensor (C, H, W) after resizing and before normalisation.
CORRUPTION = None


def _maybe_corrupt(x):
    return CORRUPTION(x) if CORRUPTION is not None else x


class FixedSubsetSampler(Sampler):
    def __init__(self, indices):
        self.indices = list(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class Transform3D:
    """Resize height and width of a (C, D, H, W) volume; depth is kept."""

    def __init__(self, size):
        self.transforms = v2.Compose([
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize(size, PIL.Image.NEAREST),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5], std=[0.5]),
        ])

    def __call__(self, x):
        x = torch.tensor(x)
        return self.transforms(x)


class SquareCenterCrop:
    """Crop the largest centred square so that resizing keeps the aspect ratio."""

    def __call__(self, img):
        h, w = TF.get_size(img)
        m = min(h, w)
        return TF.center_crop(img, [m, m])


def get_transform(dataname, size):
    if dataname.endswith('3d'):
        return Transform3D(size)
    if dataname in ['isic2018', 'covidct', 'covid']:
        return v2.Compose([
            v2.ToImage(),
            SquareCenterCrop(),
            v2.Resize([size, size]),
            v2.ToDtype(torch.float32, scale=True),
            v2.Lambda(_maybe_corrupt),
            v2.Normalize(mean=[0.5], std=[0.5]),
        ])
    return v2.Compose([
        v2.ToImage(),
        v2.Resize([size, size], PIL.Image.NEAREST),
        v2.ToDtype(torch.float32, scale=True),
        v2.Lambda(_maybe_corrupt),
        v2.Normalize(mean=[0.5], std=[0.5]),
    ])


def make_loader(dataset, cfg: Config, shuffle: bool, sampler=None):
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    kw = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device == 'cuda',
        worker_init_fn=seed_worker,
        generator=g,
    )
    if cfg.num_workers > 0:
        kw['persistent_workers'] = True
    if sampler is not None:
        return DataLoader(dataset, sampler=sampler, **kw)
    return DataLoader(dataset, shuffle=shuffle, **kw)


# --------------------------------------------------------------------------
# COVID-CT (UCSD): Zhao, Zhang, He, Xie, "COVID-CT-Dataset: a CT scan dataset
# about COVID-19", arXiv:2003.13865 (2020).  349 COVID / 397 non-COVID 2D CT
# slices with the official split lists (train 425, val 118, test 203).
# The submitted manuscript mislabelled this dataset as "Clean-CC-CCII"; the
# images and split files used here come from the GitHub mirror
# github.com/desaisrkr/https-github.com-UCSD-AI4H-COVID-CT (the original
# UCSD-AI4H/COVID-CT repository is offline).
# Expected layout under <data_dir>/covid (directory name kept for the data
# already on disk):
#   images/CT_COVID/*.png|jpg, images/CT_NonCOVID/*.png|jpg
#   splits/{train,val,test}CT_COVID.txt, splits/{train,val,test}CT_NonCOVID.txt
# Preprocessing as stated in the paper: largest centred square crop, resize
# to image_size, normalise to mean 0.5 / std 0.5.
# --------------------------------------------------------------------------
def load_covidct(cfg: Config, shuffle: bool):
    datadir = os.path.join(cfg.data_dir, 'covid')
    dataset = ImageFolder(os.path.join(datadir, 'images'), get_transform('covidct', cfg.image_size))
    ds_data, n_samples = {}, {}
    for split in ['train', 'val', 'test']:
        with open(os.path.join(datadir, f'splits/{split}CT_COVID.txt')) as f:
            data = [x.strip() for x in f.readlines()]
        with open(os.path.join(datadir, f'splits/{split}CT_NonCOVID.txt')) as f:
            data += [x.strip() for x in f.readlines()]
        data = set(data)
        idx = [x for x in range(len(dataset)) if dataset.imgs[x][0].split('/')[-1] in data]
        n_samples[split] = len(idx)
        ds_data[split] = make_loader(Subset(dataset, idx), cfg, shuffle and split == 'train')
    ds_info = {'name': 'covidct', 'n_classes': 2, 'n_samples': n_samples, 'n_channels': 3,
               'n_dims': 2, 'task': 'binary-class'}
    return ds_data, ds_info


# --------------------------------------------------------------------------
# ISIC2018 Task 3 with the official Training / Validation / Test splits.
# Expected layout under <data_dir>/isic2018 (see download_isic2018.sh):
#   ISIC2018_Task3_Training_Input/*.jpg
#   ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv
#   ISIC2018_Task3_Validation_Input/*.jpg
#   ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv
#   ISIC2018_Task3_Test_Input/*.jpg
#   ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv
# --------------------------------------------------------------------------
class ISICSplit(Dataset):
    def __init__(self, root, split, transform):
        name = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}[split]
        self.img_dir = os.path.join(root, f'ISIC2018_Task3_{name}_Input')
        gt = os.path.join(root, f'ISIC2018_Task3_{name}_GroundTruth', f'ISIC2018_Task3_{name}_GroundTruth.csv')
        self.items = []
        with open(gt) as f:
            reader = csv.DictReader(f)
            for row in reader:
                onehot = [float(row[c]) for c in ISIC_CLASSES]
                self.items.append((row['image'], int(np.argmax(onehot))))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        img = Image.open(os.path.join(self.img_dir, name + '.jpg')).convert('RGB')
        return self.transform(img), torch.tensor([label])


def isic2018_available(cfg: Config):
    root = os.path.join(cfg.data_dir, 'isic2018')
    needed = [
        'ISIC2018_Task3_Training_Input',
        'ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv',
        'ISIC2018_Task3_Validation_Input',
        'ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv',
        'ISIC2018_Task3_Test_Input',
        'ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv',
    ]
    return all(os.path.exists(os.path.join(root, n)) for n in needed)


def load_isic2018(cfg: Config, shuffle: bool):
    root = os.path.join(cfg.data_dir, 'isic2018')
    tf = get_transform('isic2018', cfg.image_size)
    ds_data, n_samples = {}, {}
    for split in ['train', 'val', 'test']:
        ds = ISICSplit(root, split, tf)
        n_samples[split] = len(ds)
        ds_data[split] = make_loader(ds, cfg, shuffle and split == 'train')
    ds_info = {'name': 'isic2018', 'n_classes': 7, 'n_samples': n_samples, 'n_channels': 3,
               'n_dims': 2, 'task': 'multi-class'}
    return ds_data, ds_info


# --------------------------------------------------------------------------
# MedMNIST v2
# --------------------------------------------------------------------------
def load_medmnist(cfg: Config, shuffle: bool):
    dataname = cfg.dataset
    info = INFO[dataname]
    classes = list(info['label'].values())
    DataClass = getattr(medmnist, info['python_class'])
    ds_data = {}
    for split in ['train', 'val', 'test']:
        dataset = DataClass(split=split, download=True, root=cfg.data_dir,
                            transform=get_transform(dataname, cfg.image_size))
        ds_data[split] = make_loader(dataset, cfg, shuffle and split == 'train')
    ds_info = {'name': dataname, 'n_classes': len(classes), 'n_samples': info['n_samples'],
               'n_channels': info['n_channels'], 'n_dims': 3 if dataname.endswith('3d') else 2,
               'task': info['task']}
    return ds_data, ds_info


def load_dataset(cfg: Config, shuffle: bool = True):
    if cfg.dataset in ('covidct', 'covid'):
        return load_covidct(cfg, shuffle)
    if cfg.dataset == 'isic2018':
        return load_isic2018(cfg, shuffle)
    return load_medmnist(cfg, shuffle)


# --------------------------------------------------------------------------
# Sub-sampling of the training set for GMM estimation
# --------------------------------------------------------------------------
def image_entropy(x: torch.Tensor, bins: int = 10) -> np.ndarray:
    """Shannon entropy of a ``bins``-bin brightness histogram, per image in a batch."""
    flat = x.reshape(x.shape[0], -1).numpy()
    h = np.apply_along_axis(lambda a: np.histogram(a, bins=bins)[0], 1, flat)
    h = h / h.sum(axis=1, keepdims=True)
    return entropy(h, axis=1)


def load_gmm_subset(cfg: Config):
    """Training subset used to fit the GMM.

    ``entropy``: the ``max_samples`` images with the highest brightness entropy.
    ``random``:  a seeded uniform sample of ``max_samples`` images.
    """
    ds_data, ds_info = load_dataset(cfg, shuffle=False)
    dataset = ds_data['train'].dataset
    n_total = len(dataset)
    limit = min(n_total, cfg.max_samples)
    if cfg.sampling == 'random':
        rng = np.random.default_rng(cfg.seed)
        idx = rng.permutation(n_total)[:limit]
    else:
        scores = []
        for x, _ in ds_data['train']:
            scores.extend(image_entropy(x).tolist())
        idx = np.argsort(np.asarray(scores))[::-1][:limit]
    loader = make_loader(dataset, cfg, shuffle=False, sampler=FixedSubsetSampler(idx))
    ds_info = dict(ds_info)
    ds_info['n_gmm_samples'] = int(limit)
    return loader, ds_info
