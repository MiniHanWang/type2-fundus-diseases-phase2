"""
explainability_validation.py
────────────────────────────
Part 6: Vessel segmentation, region masking, CAM-vessel overlap
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from PIL import Image


# ════════════════════════════════════════════════════════════════════════
#  VESSEL SEGMENTATION  (green-channel CLAHE + Frangi-like threshold)
# ════════════════════════════════════════════════════════════════════════
def segment_vessels(bgr_img: np.ndarray) -> np.ndarray:
    """
    Returns binary vessel mask (0/255) using green-channel enhancement.
    Works without scikit-image Frangi filter.
    """
    green = bgr_img[:, :, 1].copy()

    # CLAHE enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)

    # Background removal via morphological top-hat
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    tophat  = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel)

    # Threshold
    _, mask = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Refine
    small_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  small_kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small_kern)
    return mask


# ════════════════════════════════════════════════════════════════════════
#  FUNDUS ROI MASK (optic disc and macula approximations)
# ════════════════════════════════════════════════════════════════════════
def get_optic_disc_mask(img_shape: tuple, center_frac=(0.65, 0.5),
                        radius_frac=0.06) -> np.ndarray:
    """Approximate optic disc mask based on typical anatomy."""
    h, w = img_shape[:2]
    cx = int(center_frac[0] * w)
    cy = int(center_frac[1] * h)
    r  = int(radius_frac * min(h, w))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def get_macula_mask(img_shape: tuple, center_frac=(0.42, 0.5),
                    radius_frac=0.10) -> np.ndarray:
    """Approximate macular region mask."""
    h, w = img_shape[:2]
    cx = int(center_frac[0] * w)
    cy = int(center_frac[1] * h)
    r  = int(radius_frac * min(h, w))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def get_retina_mask(bgr_img: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Binarise the retina disk (non-black region)."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    return mask


# ════════════════════════════════════════════════════════════════════════
#  REGION MASKING INFERENCE
# ════════════════════════════════════════════════════════════════════════
REGIONS = ("vessels", "macula", "optic_disc", "background")


def _read_bgr_image(path: str) -> np.ndarray | None:
    path_obj = Path(path)
    try:
        data = np.fromfile(path_obj, dtype=np.uint8)
        if data.size > 0:
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is not None:
                return bgr
    except Exception:
        pass
    try:
        rgb = np.array(Image.open(path_obj).convert("RGB"))
    except Exception:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def mask_image(bgr: np.ndarray, region: str) -> np.ndarray:
    """
    Returns copy of image with the specified region blacked-out (masked).
    """
    masked = bgr.copy()
    h, w   = bgr.shape[:2]

    if region == "vessels":
        mask = segment_vessels(bgr)
    elif region == "macula":
        mask = get_macula_mask(bgr.shape)
    elif region == "optic_disc":
        mask = get_optic_disc_mask(bgr.shape)
    elif region == "background":
        retina  = get_retina_mask(bgr)
        mask    = cv2.bitwise_not(retina)  # background = non-retina
    else:
        raise ValueError(f"Unknown region: {region}")

    # Black-out masked area
    masked[mask > 0] = 0
    return masked


@torch.no_grad()
def run_masked_inference(model, img_paths: list, labels: dict,
                         transform, device: torch.device) -> pd.DataFrame:
    """
    For each region, mask images, run inference, compute AUC per task.
    Returns DataFrame: region × task AUC.
    """
    model.eval()
    tasks = list(labels.keys())

    rows = []
    for region in ["baseline"] + list(REGIONS):
        all_probs  = {t: [] for t in tasks}
        all_labels = {t: labels[t] for t in tasks}

        for img_path in img_paths:
            bgr = _read_bgr_image(img_path)
            if bgr is None:
                continue

            if region != "baseline":
                bgr = mask_image(bgr, region)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            inp = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
            logits = model(inp)

            for t in tasks:
                prob = F.softmax(logits[t], dim=1)[0, 1].item()
                all_probs[t].append(prob)

        row = {"region": region}
        for t in tasks:
            y_true = np.array(all_labels[t])
            y_prob = np.array(all_probs[t])
            valid = y_true >= 0
            y_true = y_true[valid]
            y_prob = y_prob[valid]
            if len(np.unique(y_true)) > 1:
                from sklearn.metrics import roc_auc_score
                row[f"AUC_{t}"] = round(roc_auc_score(y_true, y_prob), 4)
            else:
                row[f"AUC_{t}"] = float("nan")
        rows.append(row)

    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════
#  CAM-VESSEL OVERLAP METRIC
# ════════════════════════════════════════════════════════════════════════
def cam_vessel_overlap(cam: np.ndarray, vessel_mask: np.ndarray,
                       cam_thresh: float = 0.5) -> float:
    """
    Returns Intersection-over-Union between high-CAM region and vessel mask.
    """
    h, w = vessel_mask.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    cam_binary  = (cam_resized >= cam_thresh).astype(np.uint8)
    vessel_bin  = (vessel_mask > 0).astype(np.uint8)

    inter = np.logical_and(cam_binary, vessel_bin).sum()
    union = np.logical_or(cam_binary, vessel_bin).sum()
    return float(inter / union) if union > 0 else 0.0


# ════════════════════════════════════════════════════════════════════════
#  FIGURE: Region masking comparison bar chart
# ════════════════════════════════════════════════════════════════════════
def plot_masking_comparison(results_df: pd.DataFrame, out_path: str) -> None:
    tasks   = [c.replace("AUC_", "") for c in results_df.columns if c.startswith("AUC_")]
    regions = results_df["region"].tolist()
    x       = np.arange(len(regions))
    width   = 0.8 / max(len(tasks), 1)
    colors  = ["#2196F3", "#E91E63", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (task, color) in enumerate(zip(tasks, colors)):
        vals = results_df[f"AUC_{task}"].values
        bars = ax.bar(x + i * width, vals, width, label=task.upper(),
                      color=color, edgecolor="white", alpha=0.9)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(regions, fontsize=10)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title("Region Masking Experiment — AUC Across Tasks and Masked Regions",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved masking figure → {out_path}")
