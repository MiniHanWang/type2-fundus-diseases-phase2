"""
evaluate.py  —  Full evaluation suite: AUC, confusion matrix, calibration
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)


# ── Core metrics ─────────────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float = 0.5) -> dict:
    valid = y_true >= 0
    y_true = y_true[valid]
    y_prob = y_prob[valid]

    if len(y_true) == 0:
        return {
            "AUC": float("nan"),
            "Accuracy": float("nan"),
            "Sensitivity": float("nan"),
            "Specificity": float("nan"),
            "F1": float("nan"),
            "TP": 0,
            "TN": 0,
            "FP": 0,
            "FN": 0,
            "n_valid": 0,
        }

    y_pred = (y_prob >= threshold).astype(int)

    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")

    if y_pred.sum() == 0:
        return {"AUC": auc, "Accuracy": accuracy_score(y_true, y_pred),
                "Sensitivity": 0.0, "Specificity": 1.0, "F1": 0.0}

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1   = 2 * sens * prec / (sens + prec) if (sens + prec) > 0 else 0.0

    return {
        "AUC":         round(auc,  4),
        "Accuracy":    round(accuracy_score(y_true, y_pred), 4),
        "Sensitivity": round(sens, 4),
        "Specificity": round(spec, 4),
        "F1":          round(f1,   4),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "n_valid": int(len(y_true)),
    }


# ── Full model evaluation on a dataloader ─────────────────────────────────────
@torch.no_grad()
def evaluate_model(model, loader, device, split_name: str = "test",
                   tasks: list[str] | tuple[str, ...] | None = None) -> dict:
    model.eval()
    all_tasks = ("hba1c", "kidney", "multi")
    active_tasks = tuple(tasks) if tasks is not None else all_tasks
    all_logits  = {"hba1c": [], "kidney": [], "multi": []}
    all_labels  = {"hba1c": [], "kidney": [], "multi": []}
    all_paths   = []

    for imgs, labels, paths in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        for task in all_tasks:
            if task not in active_tasks:
                continue
            all_logits[task].append(logits[task].cpu())
            all_labels[task].append(labels[task])
        all_paths.extend(paths)

    results = {}
    for task in all_tasks:
        if task not in active_tasks:
            results[task] = {
                "AUC": float("nan"),
                "Accuracy": float("nan"),
                "Sensitivity": float("nan"),
                "Specificity": float("nan"),
                "F1": float("nan"),
                "TP": 0,
                "TN": 0,
                "FP": 0,
                "FN": 0,
                "n_valid": 0,
                "probs": np.array([]),
                "labels": np.array([]),
            }
            continue
        logit_t = torch.cat(all_logits[task], dim=0)
        prob_t  = F.softmax(logit_t, dim=1)[:, 1].numpy()
        y_true  = torch.cat(all_labels[task], dim=0).numpy()
        results[task] = compute_metrics(y_true, prob_t)
        valid = y_true >= 0
        results[task]["probs"]  = prob_t[valid]
        results[task]["labels"] = y_true[valid]

    return results


# ── ROC curve data ─────────────────────────────────────────────────────────────
def get_roc_data(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    return fpr, tpr, auc


# ── Calibration curve data ─────────────────────────────────────────────────────
def get_calibration_data(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob,
                                              n_bins=n_bins, strategy="uniform")
    return prob_true, prob_pred
