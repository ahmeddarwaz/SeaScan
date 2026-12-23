"""Data loading, label harmonization, stratified splitting, and PyTorch Dataset for ShipsNet."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATASET_NAME = "jonathan-roberts1/Ships-In-Satellite-Imagery"
CLASS_NAMES = {0: "non-navire", 1: "navire"}


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_label_mapping(hf_dataset: HFDataset) -> Dict[int, int]:
    """Return mapping from raw Hugging Face label -> harmonized label (1=navire, 0=non-navire).

    In `jonathan-roberts1/Ships-In-Satellite-Imagery`, raw 0 corresponds to ship ("ship")
    and raw 1 corresponds to no-ship ("no-ship"). We explicitly harmonize so that:
        1 = navire (positive class)
        0 = non-navire (negative class)
    """
    label_feature = hf_dataset.features.get("label")
    if label_feature is not None and hasattr(label_feature, "names") and label_feature.names:
        names = [name.lower() for name in label_feature.names]
        mapping: Dict[int, int] = {}
        for idx, name in enumerate(names):
            if "no" in name or "non" in name:
                mapping[idx] = 0
            elif "ship" in name or "navire" in name:
                mapping[idx] = 1
        if len(mapping) == 2 and set(mapping.values()) == {0, 1}:
            return mapping

    # Fallback documented in Projet_DL.pdf (HF copy: 0 = navire, 1 = non-navire)
    return {0: 1, 1: 0}


def load_shipsnet_subset(
    dataset_name: str = DEFAULT_DATASET_NAME,
    n_pos: int = 400,
    n_neg: int = 1200,
    seed: int = 42,
) -> Tuple[HFDataset, np.ndarray, np.ndarray, Dict[int, int]]:
    """Download ShipsNet from Hugging Face and sample a balanced-ratio subset (default 1,600 images).

    Returns:
        hf_split: The underlying Hugging Face Dataset split (lazy image decoding).
        selected_indices: 1D array of indices into `hf_split`.
        harmonized_labels: 1D array of harmonized binary labels (1=navire, 0=non-navire)
            aligned with `selected_indices`.
        label_mapping: Dictionary showing the applied raw -> harmonized mapping.
    """
    ds_dict = load_dataset(dataset_name)
    split_name = "train" if "train" in ds_dict else next(iter(ds_dict.keys()))
    hf_split = ds_dict[split_name]

    label_mapping = detect_label_mapping(hf_split)
    raw_labels = np.array(hf_split["label"], dtype=np.int64)
    all_harmonized = np.array([label_mapping[int(lbl)] for lbl in raw_labels], dtype=np.int64)

    pos_indices = np.where(all_harmonized == 1)[0]
    neg_indices = np.where(all_harmonized == 0)[0]

    if n_pos > len(pos_indices) or n_neg > len(neg_indices):
        raise ValueError(
            f"Requested ({n_pos} pos, {n_neg} neg) exceeds available "
            f"({len(pos_indices)} pos, {len(neg_indices)} neg)."
        )

    rng = np.random.default_rng(seed)
    chosen_pos = rng.choice(pos_indices, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg_indices, size=n_neg, replace=False)

    selected_indices = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(selected_indices)
    harmonized_labels = all_harmonized[selected_indices]

    return hf_split, selected_indices, harmonized_labels, label_mapping


def create_stratified_splits(
    indices: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Perform a stratified 70% / 15% / 15% split into train, validation, and test sets."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices,
        labels,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=seed,
    )

    relative_test_size = test_ratio / (val_ratio + test_ratio)
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=seed,
    )

    return {
        "train": (idx_train, y_train),
        "val": (idx_val, y_val),
        "test": (idx_test, y_test),
    }


class ShipsNetDataset(Dataset):
    """Memory-efficient PyTorch Dataset converting 80x80 RGB images to [0, 1] tensors on the fly."""

    def __init__(
        self,
        hf_split: HFDataset,
        indices: np.ndarray,
        labels: np.ndarray,
        expected_size: Tuple[int, int] = (80, 80),
    ) -> None:
        self.hf_split = hf_split
        self.indices = [int(i) for i in indices]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.expected_size = expected_size

    def __len__(self) -> int:
        return len(self.indices)

    def get_pil_image(self, pos: int):
        """Return the raw PIL RGB image at dataset position `pos` (for visualization)."""
        sample = self.hf_split[self.indices[pos]]
        img = sample["image"].convert("RGB")
        if img.size != self.expected_size:
            img = img.resize(self.expected_size)
        return img

    def __getitem__(self, pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.get_pil_image(pos)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # shape: (80, 80, 3)
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # shape: (3, 80, 80)
        label = torch.tensor(self.labels[pos], dtype=torch.float32)
        return tensor, label


def build_dataloaders(
    dataset_name: str = DEFAULT_DATASET_NAME,
    n_pos: int = 400,
    n_neg: int = 1200,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, object]]:
    """End-to-end data preparation: download, harmonize, stratified split, and DataLoaders."""
    set_seed(seed)
    hf_split, selected_indices, harmonized_labels, label_mapping = load_shipsnet_subset(
        dataset_name=dataset_name,
        n_pos=n_pos,
        n_neg=n_neg,
        seed=seed,
    )
    splits = create_stratified_splits(selected_indices, harmonized_labels, seed=seed)

    train_ds = ShipsNetDataset(hf_split, *splits["train"])
    val_ds = ShipsNetDataset(hf_split, *splits["val"])
    test_ds = ShipsNetDataset(hf_split, *splits["test"])

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    y_train = splits["train"][1]
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())

    metadata: Dict[str, object] = {
        "dataset_name": dataset_name,
        "label_mapping": label_mapping,
        "total_selected": len(selected_indices),
        "pos_weight": float(neg_count / pos_count) if pos_count > 0 else 1.0,
        "splits": {
            name: {
                "total": len(y),
                "navire": int((y == 1).sum()),
                "non_navire": int((y == 0).sum()),
            }
            for name, (_, y) in splits.items()
        },
        "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
    }

    return train_loader, val_loader, test_loader, metadata
