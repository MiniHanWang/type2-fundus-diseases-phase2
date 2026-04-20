"""
figures.py  —  All publication-ready figures for Phase 2
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve


PALETTE = {
    "resnet50":         "#E91E63",
    "efficientnet_b3":  "#2196F3",
    "convnext_tiny":    "#4CAF50",
    "vit_b16":          "#FF9800",
}
TASK_LABELS = {
    "hba1c":  "HbA1c Classification (≥7%)",
    "kidney": "Kidney Injury (Kidney_flag)",
    "multi":  "Multi-System Abnormality",
}


# ── Figure 2: ROC curves ──────────────────────────────────────────────────────
def plot_roc_curves(all_results: dict, out_path: str) -> None:
    """
    all_results: {backbone: {task: {"probs": ..., "labels": ..., "AUC": ...}}}
    Creates 1×3 subplot grid, one per task, each curve per backbone.
    """
    tasks = ["hba1c", "kidney", "multi"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, task in zip(axes, tasks):
        for backbone, results in all_results.items():
            if task not in results:
                continue
            y_true = results[task]["labels"]
            y_prob = results[task]["probs"]
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = results[task]["AUC"]
            ax.plot(fpr, tpr, lw=2,
                    color=PALETTE.get(backbone, "grey"),
                    label=f"{backbone} (AUC={auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5)
        ax.set_xlabel("1 − Specificity", fontsize=10)
        ax.set_ylabel("Sensitivity",     fontsize=10)
        ax.set_title(TASK_LABELS.get(task, task), fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("ROC Curves — All Backbones × All Tasks\n(Held-out Test Set)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC figure → {out_path}")


# ── Figure 5: Calibration curves ──────────────────────────────────────────────
def plot_calibration_curves(all_results: dict, out_path: str, task: str = "hba1c") -> None:
    fig, axes = plt.subplots(1, len(all_results), figsize=(5 * len(all_results), 4.5))
    if not hasattr(axes, "__len__"):
        axes = [axes]

    for ax, (backbone, results) in zip(axes, all_results.items()):
        if task not in results:
            ax.axis("off"); continue
        y_true = results[task]["labels"]
        y_prob = results[task]["probs"]
        if len(np.unique(y_true)) < 2:
            ax.axis("off"); continue

        prob_true, prob_pred = calibration_curve(y_true, y_prob,
                                                  n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, "s-",
                color=PALETTE.get(backbone, "grey"), lw=2, label=backbone)
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5, label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability", fontsize=9)
        ax.set_ylabel("Fraction of Positives",      fontsize=9)
        ax.set_title(backbone, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.set_xlim([0, 1]); ax.set_ylim([-0.05, 1.05])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(f"Calibration Curves — Task: {TASK_LABELS.get(task, task)}",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved calibration figure → {out_path}")


# ── Table 2: Model performance table ─────────────────────────────────────────
def build_performance_table(all_results: dict, out_path: str) -> pd.DataFrame:
    rows = []
    for backbone, results in all_results.items():
        for task in ("hba1c", "kidney", "multi"):
            if task not in results:
                continue
            m = results[task]
            rows.append({
                "Backbone": backbone,
                "Task":     task,
                "AUC":      m.get("AUC",         ""),
                "Accuracy": m.get("Accuracy",     ""),
                "Sensitivity": m.get("Sensitivity",""),
                "Specificity": m.get("Specificity",""),
                "F1":          m.get("F1",         ""),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Saved performance table → {out_path}")
    return df


# ── Figure: Training curves ────────────────────────────────────────────────────
def plot_training_curves(log_dir: str, out_path: str) -> None:
    log_dir = Path(log_dir)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    colors = list(PALETTE.values())

    log_files = sorted(log_dir.glob("*_training_log.csv"))
    if not log_files:
        plt.close(); return

    for i, log_file in enumerate(log_files):
        df  = pd.read_csv(log_file)
        bb  = log_file.stem.replace("_training_log", "")
        col = PALETTE.get(bb, colors[i % len(colors)])

        axes[0].plot(df["epoch"], df["train_loss"], lw=2,
                     color=col, label=bb)
        axes[1].plot(df["epoch"], df["val_mean_auc"], lw=2,
                     color=col, label=bb)
        for j, task in enumerate(("hba1c","kidney","multi")):
            if f"val_{task}_auc" in df.columns:
                axes[2].plot(df["epoch"], df[f"val_{task}_auc"], lw=1.5,
                             color=col,
                             linestyle=["-","--","-."][j],
                             label=f"{bb}/{task}", alpha=0.8)

    axes[0].set_title("Training Loss",     fontsize=11, fontweight="bold")
    axes[1].set_title("Val Mean AUC",      fontsize=11, fontweight="bold")
    axes[2].set_title("Val Per-Task AUC",  fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=9)
        ax.legend(fontsize=7, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves → {out_path}")


# ── Dataset summary figure ─────────────────────────────────────────────────────
def plot_dataset_summary(manifest_csv: str, out_path: str) -> None:
    df    = pd.read_csv(manifest_csv)
    tasks = {"label_hba1c": "HbA1c ≥7%", "label_kidney": "Kidney Injury",
             "label_multi": "Multi-System"}
    splits = ["train", "val", "test"]

    fig, axes = plt.subplots(1, len(tasks) + 1, figsize=(18, 4))

    # Split sizes
    split_counts = df["split"].value_counts()
    axes[0].bar(split_counts.index, split_counts.values,
                color=["#2196F3","#4CAF50","#E91E63"],
                edgecolor="white", alpha=0.9)
    for x, y in zip(split_counts.index, split_counts.values):
        axes[0].text(x, y + 2, str(y), ha="center", fontsize=9)
    axes[0].set_title("Dataset Split", fontsize=11, fontweight="bold")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Class distribution per task
    for ax, (col, label) in zip(axes[1:], tasks.items()):
        if col not in df.columns:
            ax.axis("off"); continue
        rows = []
        for sp in splits:
            sub  = df[df["split"] == sp]
            prev = sub[col].mean() * 100 if col in sub.columns else 0
            rows.append({"split": sp, "prevalence": prev})
        rdf = pd.DataFrame(rows)
        ax.bar(rdf["split"], rdf["prevalence"],
               color=["#2196F3","#4CAF50","#E91E63"],
               edgecolor="white", alpha=0.9)
        ax.set_title(f"{label}\nPrevalence (%)", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Dataset Summary — Phase 2 Fundus Cohort",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved dataset summary → {out_path}")
