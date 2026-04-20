"""
run_all.py  —  Master pipeline for Phase 2 Fundus Deep Learning
────────────────────────────────────────────────────────────────
Usage:
    python src/run_all.py                        # train all backbones
    python src/run_all.py --backbone resnet50    # single backbone
    python src/run_all.py --skip_train           # skip training, load checkpoints

All outputs → outputs/ folder (figures, tables, models, logs).
"""

import os, sys, json, argparse, warnings, time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
BASE = SRC.parent
OUT  = BASE / "outputs"

for sub in ("figures", "tables", "models", "logs", "gradcam"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ── imports ───────────────────────────────────────────────────────────────────
from dataset      import FundusDataset, compute_class_weights
from models       import MultiTaskFundusModel, MultiTaskLoss
from train        import train, collate_fn
from evaluate     import evaluate_model
from gradcam      import save_gradcam_figure
from figures      import (plot_roc_curves, plot_calibration_curves,
                           build_performance_table, plot_training_curves,
                           plot_dataset_summary)
from explainability_validation import (run_masked_inference,
                                       plot_masking_comparison)
from dataset      import get_gradcam_transform


MANIFEST    = str(BASE / "data" / "manifest.csv")
BACKBONES   = ["resnet50", "efficientnet_b3", "convnext_tiny"]
IMG_SIZE    = 224
BATCH_SIZE  = 16
EPOCHS      = 50
LR          = 1e-4
PATIENCE    = 8
BALANCED_SAMPLING = True
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0 if os.name == "nt" else 4
ALL_TASKS = ("hba1c", "kidney", "multi")


def parse_tasks(tasks_arg) -> list[str]:
    if tasks_arg is None:
        return list(ALL_TASKS)
    if isinstance(tasks_arg, (list, tuple)):
        tasks = [str(t).strip() for t in tasks_arg if str(t).strip()]
    else:
        tasks = [t.strip() for t in str(tasks_arg).split(",") if t.strip()]
    invalid = [t for t in tasks if t not in ALL_TASKS]
    if invalid:
        raise ValueError(f"Unsupported tasks: {invalid}. Valid tasks: {ALL_TASKS}")
    if not tasks:
        raise ValueError("At least one task must be provided.")
    return tasks


def format_duration(seconds: float) -> str:
    if seconds is None or np.isnan(seconds) or np.isinf(seconds):
        return "--:--:--"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_timestamp(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() if ts is None else ts))


# ════════════════════════════════════════════════════════════════════════════
def load_or_train(backbone: str, skip_train: bool, task_lambdas: dict | None = None,
                  tasks: list[str] | None = None) -> MultiTaskFundusModel:
    ckpt_path = OUT / "models" / f"{backbone}_best.pt"

    if skip_train and ckpt_path.exists():
        print(f"Loading checkpoint: {ckpt_path}")
        model = MultiTaskFundusModel(backbone=backbone, pretrained=False)
        ckpt  = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    else:
        train(manifest_csv=MANIFEST, backbone=backbone,
              img_size=IMG_SIZE, batch_size=BATCH_SIZE,
              num_epochs=EPOCHS, lr=LR, patience=PATIENCE,
              balanced_sampling=BALANCED_SAMPLING,
              task_lambdas=task_lambdas,
              tasks=tasks,
              output_dir=str(OUT))
        model = MultiTaskFundusModel(backbone=backbone, pretrained=False)
        ckpt  = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    return model.to(DEVICE)


# ════════════════════════════════════════════════════════════════════════
def main(args):
    pipeline_start = time.time()
    total_steps = 5
    manifest_path = Path(MANIFEST)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    def print_step_header(step_idx: int, title: str):
        elapsed = time.time() - pipeline_start
        completed_steps = step_idx - 1
        avg_step_time = elapsed / completed_steps if completed_steps > 0 else None
        remaining_steps = total_steps - completed_steps
        eta = avg_step_time * remaining_steps if avg_step_time is not None else None
        print(
            f"\n[Step {step_idx}/{total_steps}] {title} | "
            f"pipeline_elapsed={format_duration(elapsed)} | "
            f"pipeline_eta={format_duration(eta)}"
        )

    manifest_df = pd.read_csv(manifest_path)
    existing_files = int(manifest_df["image_path"].apply(lambda p: Path(str(p)).exists()).sum()) if "image_path" in manifest_df.columns else 0

    print(f"Phase 2 Pipeline | device={DEVICE} | manifest={MANIFEST}")
    print(f"Started at {format_timestamp(pipeline_start)}")
    print(f"Manifest rows={len(manifest_df)} | existing image files={existing_files}")
    task_lambdas = {
        "hba1c": args.hba1c_lambda,
        "kidney": args.kidney_lambda,
        "multi": args.multi_lambda,
    }
    requested_tasks = parse_tasks(args.tasks)
    print(f"Requested tasks: {requested_tasks}")
    print(f"Task weights: {task_lambdas}")
    backbones   = [args.backbone] if args.backbone else BACKBONES
    all_results = {}

    # ── STEP 1: Train / load each backbone ────────────────────────────────
    print_step_header(1, "Train / load backbones")
    step_start = time.time()
    num_backbones = len(backbones)
    for idx, bb in enumerate(backbones, start=1):
        backbone_start = time.time()
        print(f"\n{'─'*60}")
        print(
            f"Backbone {idx}/{num_backbones}: {bb.upper()} | "
            f"step_progress={(idx - 1) / max(num_backbones, 1) * 100:5.1f}% | "
            f"pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
        )
        print(f"{'─'*60}")
        model = load_or_train(bb, args.skip_train, task_lambdas=task_lambdas, tasks=requested_tasks)
        model.eval()

        # Test evaluation
        test_ds = FundusDataset(MANIFEST, "test", IMG_SIZE, validate_files=True)
        test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, collate_fn=collate_fn)
        results = evaluate_model(model, test_ld, DEVICE, split_name="test", tasks=requested_tasks)
        all_results[bb] = results

        # Print per-task metrics
        for task in ALL_TASKS:
            m = results[task]
            if m.get("n_valid", 0) == 0:
                print(f"  {task:8s} | skipped (no valid labels)")
                continue
            print(f"  {task:8s} | AUC={m['AUC']:.3f} Acc={m['Accuracy']:.3f} "
                  f"Sens={m['Sensitivity']:.3f} Spec={m['Specificity']:.3f} F1={m['F1']:.3f}")

        # ── Grad-CAM ────────────────────────────────────────────────────
        df_test = pd.read_csv(MANIFEST)
        df_test = df_test[df_test["split"] == "test"].reset_index(drop=True)

        for task in requested_tasks:
            label_col = {"hba1c": "label_hba1c",
                         "kidney": "label_kidney",
                         "multi":  "label_multi"}[task]
            # 4 correct positives
            pos_correct = df_test[
                (pd.to_numeric(df_test[label_col], errors="coerce") == 1) &
                df_test["image_path"].apply(lambda p: Path(p).exists())
            ]["image_path"].head(4).tolist()

            if pos_correct:
                save_gradcam_figure(
                    img_paths = pos_correct,
                    model     = model,
                    device    = DEVICE,
                    transform = None,
                    task      = task,
                    class_idx = 1,
                    out_path  = str(OUT / "gradcam" / f"{bb}_{task}_correct.png"),
                    title     = f"Grad-CAM: {bb.upper()} — {task.upper()} (Correct Positives)",
                )

    # ── STEP 2: Figures ────────────────────────────────────────────────────
        backbone_elapsed = time.time() - backbone_start
        avg_backbone_time = (time.time() - step_start) / idx
        remaining_backbones = num_backbones - idx
        step_eta = avg_backbone_time * remaining_backbones
        print(
            f"Completed backbone {bb.upper()} | step_progress={idx / max(num_backbones, 1) * 100:5.1f}% "
            f"| backbone_time={format_duration(backbone_elapsed)} "
            f"| step_eta={format_duration(step_eta)} "
            f"| pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
        )

    print(
        f"[Step 1/{total_steps}] done | step_time={format_duration(time.time() - step_start)} "
        f"| pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
    )

    print_step_header(2, "Generate figures")
    step_start = time.time()
    print("\n[Figures] Generating publication-ready figures...")

    plot_roc_curves(all_results,
                    str(OUT / "figures" / "fig2_roc_curves.png"))

    calibration_task = None
    for task in ALL_TASKS:
        if any(res[task].get("n_valid", 0) > 0 for res in all_results.values()):
            calibration_task = task
            break
    if calibration_task is not None:
        plot_calibration_curves(all_results,
                                 str(OUT / "figures" / "fig5_calibration.png"),
                                 task=calibration_task)

    plot_training_curves(str(OUT / "logs"),
                          str(OUT / "figures" / "fig_training_curves.png"))

    plot_dataset_summary(MANIFEST,
                          str(OUT / "figures" / "fig1_dataset_summary.png"))
    print(
        f"[Step 2/{total_steps}] done | step_time={format_duration(time.time() - step_start)} "
        f"| pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
    )

    # ── STEP 3: Tables ─────────────────────────────────────────────────────
    print_step_header(3, "Build tables")
    step_start = time.time()
    print("\n[Tables] Building performance tables...")
    build_performance_table(all_results,
                             str(OUT / "tables" / "table2_model_performance.csv"))

    # Dataset summary table
    df_all = pd.read_csv(MANIFEST)
    summary_rows = []
    for sp in ("train", "val", "test"):
        sub = df_all[df_all["split"] == sp]
        r   = {"Split": sp, "N_images": len(sub),
               "N_subjects": sub["subject_id"].nunique()}
        for col, label in [("label_hba1c","HbA1c≥7%"),
                            ("label_kidney","Kidney"),
                            ("label_multi","MultiSystem")]:
            if col in sub.columns:
                values = pd.to_numeric(sub[col], errors="coerce")
                r[f"Prev_{label}(%)"] = round(values.mean() * 100, 1) if values.notna().any() else np.nan
        summary_rows.append(r)
    pd.DataFrame(summary_rows).to_csv(
        str(OUT / "tables" / "table1_dataset_summary.csv"), index=False)
    print(
        f"[Step 3/{total_steps}] done | step_time={format_duration(time.time() - step_start)} "
        f"| pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
    )

    # ── STEP 4: Region masking (use best backbone) ──────────────────────
    print_step_header(4, "Run region masking")
    step_start = time.time()
    best_bb   = backbones[0]   # or choose by AUC
    best_model = load_or_train(best_bb, skip_train=True, task_lambdas=task_lambdas, tasks=requested_tasks)
    best_model.eval()

    df_test   = pd.read_csv(MANIFEST)
    df_test   = df_test[df_test["split"] == "test"].reset_index(drop=True)
    test_paths = df_test["image_path"].apply(
        lambda p: p if Path(p).exists() else None
    ).dropna().head(50).tolist()  # subset for speed

    labels_for_mask = {}
    available_mask_tasks = []
    for task, col in {"hba1c":"label_hba1c","kidney":"label_kidney","multi":"label_multi"}.items():
        if task not in requested_tasks:
            continue
        vals = pd.to_numeric(
            df_test.loc[df_test["image_path"].isin(test_paths), col],
            errors="coerce",
        )
        if vals.notna().sum() > 0 and vals.dropna().nunique() > 1:
            labels_for_mask[task] = vals.fillna(-1).astype(int).tolist()
            available_mask_tasks.append(task)

    if available_mask_tasks:
        tf = get_gradcam_transform(IMG_SIZE)
        masking_results = run_masked_inference(
            best_model, test_paths, labels_for_mask, tf, DEVICE)
        masking_results.to_csv(
            str(OUT / "tables" / "table_masking_experiment.csv"), index=False)
        plot_masking_comparison(
            masking_results,
            str(OUT / "figures" / "fig4_region_masking.png"))
    else:
        print("[Masking] Skipped: no task has enough valid test labels.")
    print(
        f"[Step 4/{total_steps}] done | step_time={format_duration(time.time() - step_start)} "
        f"| pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
    )

    # ── STEP 5: Save all metrics as JSON ───────────────────────────────────
    print_step_header(5, "Save metrics JSON")
    step_start = time.time()
    safe_results = {}
    for bb, res in all_results.items():
        safe_results[bb] = {}
        for task, m in res.items():
            safe_results[bb][task] = {
                k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in m.items()
            }
    with open(str(OUT / "all_results.json"), "w") as f:
        json.dump(safe_results, f, indent=2)
    print(
        f"[Step 5/{total_steps}] done | step_time={format_duration(time.time() - step_start)} "
        f"| pipeline_elapsed={format_duration(time.time() - pipeline_start)}"
    )

    total_elapsed = time.time() - pipeline_start
    print("\n" + "=" * 60)
    print("Phase 2 pipeline COMPLETE")
    print(f"Finished at {format_timestamp()}")
    print(f"Total pipeline time: {format_duration(total_elapsed)}")
    print(f"All outputs → {OUT}")
    print("=" * 60)


# ════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone",    default=None,
                        choices=["resnet50","efficientnet_b3","convnext_tiny",None])
    parser.add_argument("--skip_train",  action="store_true",
                        help="Skip training; load existing checkpoints")
    parser.add_argument("--epochs",      type=int, default=50)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--img_size",    type=int, default=224)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--tasks",       type=str, default="hba1c,kidney,multi",
                        help="Comma-separated task subset, e.g. kidney or kidney,multi")
    parser.add_argument("--hba1c_lambda",  type=float, default=1.0)
    parser.add_argument("--kidney_lambda", type=float, default=1.0)
    parser.add_argument("--multi_lambda",  type=float, default=0.5)
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early stopping patience. Set to 0 or a negative value to disable early stopping.",
    )
    parser.add_argument(
        "--no_balanced_sampling",
        action="store_true",
        help="Disable multitask weighted sampling for the training split.",
    )
    args = parser.parse_args()

    EPOCHS     = args.epochs
    BATCH_SIZE = args.batch_size
    IMG_SIZE   = args.img_size
    LR         = args.lr
    PATIENCE   = args.patience
    BALANCED_SAMPLING = not args.no_balanced_sampling

    main(args)
