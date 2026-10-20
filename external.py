"""External test sets for E11 (zero-shot evaluation of models trained on the paper's datasets).

Pairs (source dataset -> external set, class mapping):
  isic2018  -> isic2019ext: ISIC 2019 training images that are NOT in ISIC 2018 Task 3
               (train/val/test), i.e. the BCN20000 and MSK contributions; SCC and UNK
               rows are dropped; AK is mapped to AKIEC.  Same 7 classes and order as the
               ISIC2018 loader (ISIC_CLASSES).  Full-resolution pipeline (square crop,
               resize to image_size).
  dermamnist -> isic2019ext28: the same images through the DermaMNIST pipeline:
               resized to 28x28 (bicubic, as MedMNIST does) and then to image_size
               with nearest-neighbour interpolation.  DermaMNIST label order is
               ['akiec','bcc','bkl','df','mel','nv','vasc'] (MedMNIST INFO), mapped here.
  covidct   -> covidctset: COVID-CTset part 1 (Rahimzadeh et al. 2021, figshare), a
               folder tree with class directories; images are 16-bit TIFF slices that
               are min-max scaled to 8 bit.  Directory names containing 'covid' map to
               the COVID class and the others ('normal') to NonCOVID.  Used only if
               both classes are present after extraction.
Each loader returns (DataLoader, info) with info['mapping'] documenting the classes.
"""
import csv
import os

import numpy as np
import PIL
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from config import Config
from datasets import ISIC_CLASSES, SquareCenterCrop, get_transform

DERMA_ORDER = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']   # MedMNIST DermaMNIST label order
ISIC_TO_DERMA = {c: DERMA_ORDER.index(c.lower()) for c in ISIC_CLASSES}


def isic2018_ids(data_dir):
    ids = set()
    root = os.path.join(data_dir, 'isic2018')
    for name in ['Training', 'Validation', 'Test']:
        gt = os.path.join(root, f'ISIC2018_Task3_{name}_GroundTruth', f'ISIC2018_Task3_{name}_GroundTruth.csv')
        if os.path.exists(gt):
            with open(gt) as f:
                for row in csv.DictReader(f):
                    ids.add(row['image'])
    return ids


def isic2019_items(data_dir):
    """[(image_id, label index in ISIC_CLASSES)] for ISIC2019 images not in ISIC2018."""
    root = os.path.join(data_dir, 'isic2019')
    gt = os.path.join(root, 'ISIC_2019_Training_GroundTruth.csv')
    exclude = isic2018_ids(data_dir)
    items, n_excluded, n_dropped = [], 0, 0
    cols = {'MEL': 'MEL', 'NV': 'NV', 'BCC': 'BCC', 'AKIEC': 'AK', 'BKL': 'BKL', 'DF': 'DF', 'VASC': 'VASC'}
    with open(gt) as f:
        for row in csv.DictReader(f):
            if row['image'] in exclude:
                n_excluded += 1
                continue
            if float(row.get('SCC', 0)) > 0.5 or float(row.get('UNK', 0)) > 0.5:
                n_dropped += 1
                continue
            onehot = [float(row[cols[c]]) for c in ISIC_CLASSES]
            if max(onehot) < 0.5:
                n_dropped += 1
                continue
            items.append((row['image'], int(np.argmax(onehot))))
    return items, dict(n_excluded_isic2018=n_excluded, n_dropped_scc_unk=n_dropped, n_images=len(items),
                       image_dir=os.path.join(root, 'ISIC_2019_Training_Input'))


class ImageListDataset(Dataset):
    def __init__(self, items, img_dir, transform, ext='.jpg', loader=None):
        self.items, self.img_dir, self.transform, self.ext = items, img_dir, transform, ext
        self.loader = loader or (lambda p: Image.open(p).convert('RGB'))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        img = self.loader(os.path.join(self.img_dir, name + self.ext))
        return self.transform(img), torch.tensor([label])


def medmnist28_transform(size):
    """Mimic the MedMNIST pipeline: resize to 28x28 (bicubic), then the paper's nearest resize."""
    return v2.Compose([
        v2.ToImage(),
        SquareCenterCrop(),
        v2.Resize([28, 28], PIL.Image.BICUBIC, antialias=True),
        v2.Resize([size, size], PIL.Image.NEAREST),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5], std=[0.5]),
    ])


def tiff16_loader(path):
    img = Image.open(path)
    arr = np.asarray(img).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo + 1e-6) * 255.0
    return Image.fromarray(arr.astype(np.uint8)).convert('RGB')


def covidctset_items(data_dir):
    root = os.path.join(data_dir, 'covidctset')
    items = []
    for dirpath, _, files in os.walk(root):
        parts = [p.lower() for p in os.path.relpath(dirpath, root).split(os.sep)]
        # Layout of the figshare archive: "<archive folder>/COVID19+/covidN/patientX/+/IM.tif"
        # and "<archive folder>/NORMAL/normalN/patientY/-/IM.tif".  The archive folder itself
        # is named "COVID-CTset part1", so the class must be read from the CLASS folder
        # (second component), never from any component containing "covid".
        cls = parts[1] if len(parts) >= 2 else ''
        if cls.startswith('covid19'):
            label = 0            # CT_COVID in the ImageFolder order of the source dataset
        elif cls.startswith('normal'):
            label = 1            # CT_NonCOVID
        else:
            continue
        for fn in files:
            if fn.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                items.append((os.path.relpath(os.path.join(dirpath, fn), root), label))
    counts = {0: sum(1 for _, l in items if l == 0), 1: sum(1 for _, l in items if l == 1)}
    return items, dict(n_images=len(items), counts=counts, image_dir=root)


def load_external(cfg: Config, name: str):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=cfg.device == 'cuda')
    if name == 'isic2019ext':
        items, info = isic2019_items(cfg.data_dir)
        ds = ImageListDataset(items, info['image_dir'], get_transform('isic2018', cfg.image_size))
        info.update(source='isic2018', classes=ISIC_CLASSES, mapping='ISIC2019 columns MEL,NV,BCC,AK->AKIEC,BKL,DF,VASC; SCC/UNK dropped; HAM10000 (ISIC2018 ids) excluded',
                    task='multi-class', n_classes=7)
        return DataLoader(ds, **kw), info
    if name == 'isic2019ext28':
        items, info = isic2019_items(cfg.data_dir)
        items = [(n, ISIC_TO_DERMA[ISIC_CLASSES[l]]) for n, l in items]
        ds = ImageListDataset(items, info['image_dir'], medmnist28_transform(cfg.image_size))
        info.update(source='dermamnist', classes=DERMA_ORDER, mapping='as isic2019ext, relabelled to the DermaMNIST order; images downscaled to 28 px (bicubic) then nearest-resized, as MedMNIST',
                    task='multi-class', n_classes=7)
        return DataLoader(ds, **kw), info
    if name == 'covidctset':
        items, info = covidctset_items(cfg.data_dir)
        ds = ImageListDataset(items, info['image_dir'], get_transform('covidct', cfg.image_size), ext='', loader=tiff16_loader)
        info.update(source='covidct', classes=['COVID', 'NonCOVID'], mapping='COVID-CTset part 1 (95 COVID patients, 108 normal persons, all slices of each series); class folder COVID19+ -> COVID (0), NORMAL -> NonCOVID (1); 16-bit TIFF min-max scaled to 8 bit',
                    task='binary-class', n_classes=2)
        return DataLoader(ds, **kw), info
    raise ValueError(name)
