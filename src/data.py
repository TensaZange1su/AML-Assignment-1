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


def inferred_track_ids(paths):
    """Extract track IDs from GTSRB filenames."""
    track_ids = []

    for path in paths:
        file_path = Path(path)

        class_id = file_path.parent.name
        track_id = file_path.stem.split("_")[0]

        track_ids.append(f"{class_id}_{track_id}")

    return np.asarray(track_ids)


def grouped_split(labels, groups, val_ratio=0.2, seed=SEED):
    """Split tracks within each class without track overlap."""
    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    for class_id in np.unique(labels):
        class_groups = np.unique(groups[labels == class_id])
        shuffled_groups = rng.permutation(class_groups)

        val_count = max(1, round(len(class_groups) * val_ratio))

        val_groups = shuffled_groups[:val_count]
        class_mask = np.isin(groups, class_groups)

        class_indices = np.flatnonzero(class_mask)
        val_mask = np.isin(groups[class_indices], val_groups)

        val_indices.extend(class_indices[val_mask])
        train_indices.extend(class_indices[~val_mask])

    train_indices = rng.permutation(train_indices)
    val_indices = rng.permutation(val_indices)

    return train_indices, val_indices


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
