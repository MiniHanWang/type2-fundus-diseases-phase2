"""
dataset.py  —  FundusDataset with augmentation
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


# ── Augmentation pipelines ────────────────────────────────────────────────────
def get_transform(split: str, img_size: int = 224):
    if split == "train":
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            T.RandomAffine(degrees=0, shear=10),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])
    else:  # val / test
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])


def get_gradcam_transform(img_size: int = 224):
    """Transform for Grad-CAM (no random ops)."""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────
class FundusDataset(Dataset):
    """
    Multi-task fundus dataset.
    Returns (image_tensor, labels_dict) where labels_dict contains:
        hba1c   : int (0/1)
        kidney  : int (0/1)
        multi   : int (0/1)
    """

    TASKS = {
        "hba1c":  "label_hba1c",
        "kidney": "label_kidney",
        "multi":  "label_multi",
    }

    def __init__(self,
                 manifest_csv: str,
                 split: str = "train",
                 img_size: int = 224,
                 validate_files: bool = True,
                 tasks: list[str] | tuple[str, ...] | None = None,
                 require_any_label: bool = False):

        df_all = pd.read_csv(manifest_csv)
        self.df = df_all[df_all["split"] == split].reset_index(drop=True)
        self.transform = get_transform(split, img_size)
        self.img_size  = img_size
        self.split     = split
        self.tasks     = tuple(tasks) if tasks is not None else tuple(self.TASKS.keys())

        if validate_files:
            valid_mask = self.df["image_path"].apply(lambda p: Path(p).exists())
            n_missing  = (~valid_mask).sum()
            if n_missing > 0:
                print(f"[FundusDataset] WARNING: {n_missing} missing files dropped "
                      f"from {split} split.")
            self.df = self.df[valid_mask].reset_index(drop=True)

        if require_any_label:
            label_mask = pd.Series(False, index=self.df.index)
            for task in self.tasks:
                col = self.TASKS[task]
                vals = pd.to_numeric(self.df[col], errors="coerce")
                label_mask = label_mask | vals.notna()
            n_dropped = int((~label_mask).sum())
            if n_dropped > 0:
                print(
                    f"[FundusDataset] WARNING: {n_dropped} samples without labels for "
                    f"tasks={self.tasks} dropped from {split} split."
                )
            self.df = self.df[label_mask].reset_index(drop=True)

        print(f"[FundusDataset] {split:5s}: {len(self.df)} images | "
              f"classes — hba1c {self._class_dist('label_hba1c')} | "
              f"kidney {self._class_dist('label_kidney')} | "
              f"multi {self._class_dist('label_multi')}")

    def _class_dist(self, col):
        if col in self.df.columns:
            vc = self.df[col].value_counts().sort_index()
            return dict(vc)
        return "N/A"

    def __len__(self):
        return len(self.df)

    def _load_image(self, path: str) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Cannot read image: {path}") from exc

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = self._load_image(row["image_path"])
        image = self.transform(image)

        labels = {}
        for task, col in self.TASKS.items():
            val = row.get(col, 0)
            labels[task] = int(val) if not pd.isna(val) else -1

        return image, labels, str(row["image_path"])


# ── Class weights for imbalance handling ─────────────────────────────────────
def compute_class_weights(manifest_csv: str, task_col: str) -> torch.Tensor:
    df  = pd.read_csv(manifest_csv)
    df  = df[df["split"] == "train"]
    vals = pd.to_numeric(df[task_col], errors="coerce").dropna().astype(int)
    vc  = vals.value_counts().sort_index()
    if len(vc) != 2:
        return None
    n   = len(vals)
    weights = n / (len(vc) * vc)
    return torch.tensor(weights.values, dtype=torch.float32)


def compute_task_class_stats(manifest_csv: str, split: str = "train") -> dict:
    df = pd.read_csv(manifest_csv)
    df = df[df["split"] == split].reset_index(drop=True)

    stats = {}
    for task, col in FundusDataset.TASKS.items():
        vals = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
        vc = vals.value_counts().sort_index()
        stats[task] = {
            "n_valid": int(len(vals)),
            "counts": {int(k): int(v) for k, v in vc.items()},
        }
    return stats


def build_multitask_sampler(
    manifest_csv: str,
    split: str = "train",
    min_weight: float = 0.5,
    max_weight: float = 5.0,
    tasks: list[str] | tuple[str, ...] | None = None,
):
    """
    Build a weighted sampler that balances examples across all valid tasks.

    Each sample receives the mean inverse-frequency weight of its available
    task labels. Missing task labels are ignored for that sample.
    """
    df = pd.read_csv(manifest_csv)
    df = df[df["split"] == split].reset_index(drop=True)
    if df.empty:
        return None, None

    active_tasks = tuple(tasks) if tasks is not None else tuple(FundusDataset.TASKS.keys())
    label_mask = pd.Series(False, index=df.index)
    for task in active_tasks:
        col = FundusDataset.TASKS[task]
        vals = pd.to_numeric(df[col], errors="coerce")
        label_mask = label_mask | vals.notna()
    df = df[label_mask].reset_index(drop=True)
    if df.empty:
        return None, None

    class_weight_maps = {}
    for task in active_tasks:
        col = FundusDataset.TASKS[task]
        vals = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
        vc = vals.value_counts().sort_index()
        if len(vc) == 2:
            n = len(vals)
            class_weight_maps[task] = {int(cls): float(n / (2 * count)) for cls, count in vc.items()}

    sample_weights = []
    for _, row in df.iterrows():
        task_weights = []
        for task in active_tasks:
            col = FundusDataset.TASKS[task]
            class_map = class_weight_maps.get(task)
            if class_map is None:
                continue
            val = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if pd.isna(val):
                continue
            val = int(val)
            if val in class_map:
                task_weights.append(class_map[val])

        sample_weights.append(float(np.mean(task_weights)) if task_weights else 1.0)

    weights = np.asarray(sample_weights, dtype=np.float64)
    weights = weights / max(weights.mean(), 1e-8)
    weights = np.clip(weights, min_weight, max_weight)
    weight_tensor = torch.as_tensor(weights, dtype=torch.double)

    sampler = WeightedRandomSampler(
        weights=weight_tensor,
        num_samples=len(weight_tensor),
        replacement=True,
    )
    return sampler, weight_tensor
