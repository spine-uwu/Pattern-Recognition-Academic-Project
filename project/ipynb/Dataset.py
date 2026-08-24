"""
C-NMC dataset classes, pulled out of the notebook into a real module.

Why this file needs to exist at all: PyTorch's DataLoader spawns worker
processes when num_workers > 0, and those workers get objects (including
target_transform / Dataset instances) via pickling. Classes defined inside
a notebook cell live in the `__main__` module and can't be pickled/reimported
by a spawned worker -> RuntimeError / PicklingError as soon as NUM_WORKERS > 0.
Defining them here, in a real importable module, fixes that on every platform.

Usage from the notebook:

    from dataset import CLASS_TO_IDX, make_imagefolder, CSVLabeledImageDataset

Also remember to guard your training-launch cell (or a script version of it)
with:

    if __name__ == "__main__":
        ...  # DataLoader iteration / training loop

on Windows, since it uses spawn-based multiprocessing.
"""

import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets

# Fixed class -> index mapping used everywhere (training folds AND test CSV),
# so label indices are guaranteed consistent across both. This matches the
# CSV's own convention (0=hem, 1=all) rather than trusting ImageFolder's
# default alphabetical assignment (which would give all=0, hem=1 -- the
# OPPOSITE of the CSV, and a silent bug if left unhandled).
CLASS_TO_IDX = {"hem": 0, "all": 1}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}  # {0: 'hem', 1: 'all'}


class RemapLabel:
    """Picklable replacement for a lambda target_transform (lambdas can't be
    pickled by spawn-based multiprocessing, which DataLoader uses whenever
    num_workers > 0)."""

    def __init__(self, remap):
        self.remap = remap

    def __call__(self, y):
        return self.remap[y]


def make_imagefolder(root, transform):
    """
    ImageFolder assigns class_to_idx alphabetically by default: {"all": 0, "hem": 1}.
    That's the OPPOSITE of the C-NMC CSV convention (hem=0, all=1). This wrapper
    remaps targets to the fixed CLASS_TO_IDX so training data and the CSV-based
    test dataset always share the same label indices.
    """
    ds = datasets.ImageFolder(root, transform=transform)
    if ds.class_to_idx != CLASS_TO_IDX:
        remap = {old_idx: CLASS_TO_IDX[cls_name] for cls_name, old_idx in ds.class_to_idx.items()}
        ds.target_transform = RemapLabel(remap)
        ds.class_to_idx = CLASS_TO_IDX
    return ds


class CSVLabeledImageDataset(Dataset):
    """
    C-NMC test set: flat folder of images + a CSV mapping 'new_names' -> 'labels'
    (0=hem, 1=all), instead of ImageFolder's class-subfolder layout.
    """

    def __init__(self, img_dir, csv_path, filename_col, label_col, transform=None):
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_path)
        self.filename_col = filename_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, str(row[self.filename_col]))
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # labels column is already the integer 0/1 matching CLASS_TO_IDX
        # directly (0=hem, 1=all) -- no name->index lookup needed.
        label = int(row[self.label_col])
        return image, label
