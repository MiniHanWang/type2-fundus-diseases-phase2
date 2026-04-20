"""
models.py  —  Multi-task classification heads on top of various backbones
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


def _configure_torch_cache() -> Path:
    current = os.environ.get("TORCH_HOME")
    if current:
        cache_dir = Path(current)
    else:
        cache_dir = Path(__file__).resolve().parent.parent / ".cache" / "torch"
        os.environ["TORCH_HOME"] = str(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


TORCH_CACHE_DIR = _configure_torch_cache()


# ── shared classification head ────────────────────────────────────────────────
class TaskHead(nn.Module):
    def __init__(self, in_features: int, n_classes: int = 2, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# ── Multi-task wrapper ────────────────────────────────────────────────────────
class MultiTaskFundusModel(nn.Module):
    """
    Shared backbone + three independent task heads:
        hba1c   : HbA1c ≥7% vs <7%
        kidney  : Kidney_flag
        multi   : Multi-system abnormality (≥2 systems)
    """
    BACKBONES = ("resnet50", "efficientnet_b3", "convnext_tiny")

    def __init__(self, backbone: str = "resnet50",
                 pretrained: bool = True,
                 dropout: float = 0.4):
        super().__init__()
        assert backbone in self.BACKBONES, \
            f"backbone must be one of {self.BACKBONES}"
        self.backbone_name = backbone
        self.backbone, self.feat_dim = self._build_backbone(backbone, pretrained)
        self.head_hba1c  = TaskHead(self.feat_dim, 2, dropout)
        self.head_kidney = TaskHead(self.feat_dim, 2, dropout)
        self.head_multi  = TaskHead(self.feat_dim, 2, dropout)

    # ── backbone builders ──────────────────────────────────────────────────────
    def _build_backbone(self, name, pretrained):
        if name == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            m = tvm.resnet50(weights=weights)
            feat_dim = m.fc.in_features
            m.fc = nn.Identity()
            return m, feat_dim

        elif name == "efficientnet_b3":
            weights = tvm.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
            m = tvm.efficientnet_b3(weights=weights)
            feat_dim = m.classifier[1].in_features
            m.classifier = nn.Identity()
            return m, feat_dim

        elif name == "convnext_tiny":
            weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            m = tvm.convnext_tiny(weights=weights)
            feat_dim = m.classifier[2].in_features
            m.classifier = nn.Identity()
            return m, feat_dim

    # ── forward ────────────────────────────────────────────────────────────────
    def forward(self, x):
        feat = self.backbone(x)
        if feat.dim() > 2:   # some backbones return (B, C, H, W)
            feat = feat.flatten(1)
        return {
            "hba1c":  self.head_hba1c(feat),
            "kidney": self.head_kidney(feat),
            "multi":  self.head_multi(feat),
        }

    # ── last conv layer name (for Grad-CAM) ────────────────────────────────────
    @property
    def gradcam_layer(self) -> str:
        if self.backbone_name == "resnet50":
            return "backbone.layer4"
        elif self.backbone_name == "efficientnet_b3":
            return "backbone.features"
        elif self.backbone_name == "convnext_tiny":
            return "backbone.features"
        return "backbone"


# ── Multi-task loss ───────────────────────────────────────────────────────────
class MultiTaskLoss(nn.Module):
    """
    Weighted cross-entropy for each task, combined with learnable task weights.
    λ weights start equal; can be frozen or jointly optimised.
    """
    def __init__(self, class_weights: dict = None, task_lambdas: dict = None,
                 active_tasks: list[str] | tuple[str, ...] | None = None):
        """
        class_weights : {"hba1c": Tensor(2), "kidney": Tensor(2), "multi": Tensor(2)}
        task_lambdas  : {"hba1c": float, "kidney": float, "multi": float}
        """
        super().__init__()
        self.class_weights = class_weights or {}
        lam = task_lambdas or {"hba1c": 1.0, "kidney": 1.0, "multi": 0.5}
        self.lambdas = lam
        self.active_tasks = tuple(active_tasks) if active_tasks is not None else ("hba1c", "kidney", "multi")

    def forward(self, logits: dict, targets: dict, device):
        total = None
        losses = {}
        for task in ("hba1c", "kidney", "multi"):
            if task not in self.active_tasks:
                losses[task] = float("nan")
                continue
            y = targets[task].to(device)
            valid = y >= 0
            if valid.sum().item() == 0:
                losses[task] = float("nan")
                continue

            y_task = y[valid]
            logits_task = logits[task][valid]
            w = self.class_weights.get(task, None)
            if w is not None:
                w = w.to(device)
            loss = F.cross_entropy(logits_task, y_task, weight=w)
            losses[task] = loss.item()
            total = self.lambdas[task] * loss if total is None else total + self.lambdas[task] * loss

        if total is None:
            raise RuntimeError("No valid task labels were available in the current batch.")
        return total, losses
