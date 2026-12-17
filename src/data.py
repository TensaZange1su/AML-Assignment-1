"""Dataset loading helpers for GTSRB."""

from pathlib import Path
import random
import numpy as np
import torch
from torchvision import datasets, transforms

SEED = 2807
NUM_CLASSES = 43
IMAGE_SIZE = 32


def set_seed(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_gtsrb_transform(image_size: int = IMAGE_SIZE):
    """Return the common resize and tensor conversion transform."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def load_gtsrb(data_dir: str | Path = "./data", download: bool = True):
    """Load GTSRB train and test datasets using a consistent transform.

    The returned torchvision datasets keep labels as integers in [0, 42].
    The test split must be reserved for final evaluation only.
    """
    transform = get_gtsrb_transform()
    train_set = datasets.GTSRB(root=str(data_dir), split="train", download=download, transform=transform)
    test_set = datasets.GTSRB(root=str(data_dir), split="test", download=download, transform=transform)

    return train_set, test_set



def dataset_to_numpy(dataset):
    """Convert torchvision image dataset to arrays, labels and paths."""
    images = np.stack([image.numpy() for image, _ in dataset]).astype(np.float32)
    labels = np.asarray([label for _, label in dataset], dtype=np.int64)

    paths = [
        dataset._samples[i][0]
        for i in range(len(dataset))
    ]

    return images, labels, paths

def random_split(labels, val_ratio=0.2, seed=SEED):
    """Stratified train/validation split."""
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=seed,
        stratify=labels
    )
    return train_idx, val_idx


def inferred_track_ids(paths, block_size=30):
    """
    Provisional grouping based on filename order.
    These are NOT verified physical track IDs.
    """
    return np.arange(len(paths)) // block_size


def grouped_split(labels, groups, val_ratio=0.2, seed=SEED):
    """Split data by groups to prevent group overlap."""
    from sklearn.model_selection import GroupShuffleSplit

    indices = np.arange(len(labels))
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_ratio,
        random_state=seed
    )

    train_idx, val_idx = next(
        splitter.split(indices, labels, groups)
    )
    return train_idx, val_idx


def make_splits(labels, paths, val_ratio=0.2, seed=SEED):
    """Create random and provisional grouped splits."""
    random_train, random_val = random_split(
        labels, val_ratio, seed
    )

    groups = inferred_track_ids(paths)

    grouped_train, grouped_val = grouped_split(
        labels, groups, val_ratio, seed
    )

    return {
        "random": (random_train, random_val),
        "grouped": (grouped_train, grouped_val),
        "groups": groups
    }
