"""
train.py  —  Training loop with early stopping, LR scheduling, logging
"""

import os, time, json, argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from dataset import (
    FundusDataset,
    build_multitask_sampler,
    compute_class_weights,
    compute_task_class_stats,
)
from models  import MultiTaskFundusModel, MultiTaskLoss
from evaluate import evaluate_model

NUM_WORKERS = 0 if os.name == "nt" else 4
PROGRESS_PRINT_EVERY = 20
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


def _format_duration(seconds: float) -> str:
    if seconds is None or np.isnan(seconds) or np.isinf(seconds):
        return "--:--:--"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_timestamp(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() if ts is None else ts))


# ── Collate with dict labels ──────────────────────────────────────────────────
def collate_fn(batch):
    imgs   = torch.stack([b[0] for b in batch])
    paths  = [b[2] for b in batch]
    labels = {task: torch.tensor([b[1][task] for b in batch], dtype=torch.long)
              for task in ("hba1c", "kidney", "multi")}
    return imgs, labels, paths


# ── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, scaler,
                    epoch: int | None = None, num_epochs: int | None = None):
    model.train()
    total_loss = 0.0
    task_losses = {"hba1c": 0.0, "kidney": 0.0, "multi": 0.0}
    epoch_start = time.time()
    total_batches = len(loader)

    for batch_idx, (imgs, labels, _) in enumerate(loader, start=1):
        imgs = imgs.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss, tl = criterion(logits, labels, device)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        for t in task_losses:
            if not np.isnan(tl[t]):
                task_losses[t] += tl[t]

        should_print = (
            batch_idx == 1
            or batch_idx == total_batches
            or batch_idx % PROGRESS_PRINT_EVERY == 0
        )
        if should_print:
            elapsed = time.time() - epoch_start
            avg_batch_time = elapsed / batch_idx
            epoch_eta = avg_batch_time * (total_batches - batch_idx)
            pct = 100.0 * batch_idx / max(total_batches, 1)
            epoch_prefix = (
                f"Epoch {epoch:03d}/{num_epochs:03d}"
                if epoch is not None and num_epochs is not None
                else "Epoch"
            )
            print(
                f"  {epoch_prefix} | batch {batch_idx:03d}/{total_batches:03d} "
                f"({pct:5.1f}%) | elapsed={_format_duration(elapsed)} "
                f"| eta={_format_duration(epoch_eta)} | loss={loss.item():.4f}"
            )

    n = len(loader)
    mean_task_losses = {}
    for t, v in task_losses.items():
        mean_task_losses[t] = v / n if n > 0 and not np.isnan(v) else float("nan")
    return total_loss / n, mean_task_losses


# ── Main train function ────────────────────────────────────────────────────────
def train(
    manifest_csv : str,
    backbone     : str  = "resnet50",
    img_size     : int  = 224,
    batch_size   : int  = 16,
    num_epochs   : int  = 50,
    lr           : float = 1e-4,
    weight_decay : float = 1e-4,
    patience     : int  = 8,
    balanced_sampling: bool = True,
    task_lambdas : dict | None = None,
    tasks        : list[str] | tuple[str, ...] | str | None = None,
    output_dir   : str  = "outputs",
):
    manifest_path = Path(manifest_csv)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out       = Path(output_dir)
    model_dir = out / "models"
    log_dir   = out / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    train_start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training  backbone={backbone}  device={device}")
    print(f"Started at {_format_timestamp(train_start_time)}")
    print(f"Early stopping: {'disabled' if patience <= 0 else f'patience={patience}'}")
    requested_tasks = parse_tasks(tasks)
    if task_lambdas is None:
        task_lambdas = {"hba1c": 1.0, "kidney": 1.0, "multi": 0.5}
    task_lambdas = {task: float(task_lambdas.get(task, 1.0)) for task in ALL_TASKS}
    print(f"Requested tasks: {requested_tasks}")
    print(f"Task weights: {task_lambdas}")
    print(f"{'='*60}")

    # ── data ──────────────────────────────────────────────────────────────────
    train_ds = FundusDataset(
        manifest_csv, "train", img_size,
        tasks=requested_tasks, require_any_label=True,
    )
    val_ds   = FundusDataset(
        manifest_csv, "val", img_size,
        tasks=requested_tasks, require_any_label=True,
    )
    train_sampler = None
    sampler_weights = None
    if balanced_sampling:
        train_sampler, sampler_weights = build_multitask_sampler(
            manifest_csv, split="train", tasks=requested_tasks
        )

    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=(train_sampler is None),
                          sampler=train_sampler, num_workers=NUM_WORKERS,
                          collate_fn=collate_fn, pin_memory=(device.type == "cuda"))
    val_ld   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=NUM_WORKERS, collate_fn=collate_fn,
                          pin_memory=(device.type == "cuda"))
    print(
        f"Dataset summary | train_images={len(train_ds)} val_images={len(val_ds)} "
        f"| train_batches={len(train_ld)} val_batches={len(val_ld)} "
        f"| batch_size={batch_size}"
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        manifest_df = pd.read_csv(manifest_path)
        total_rows = len(manifest_df)
        existing_files = int(manifest_df["image_path"].apply(lambda p: Path(str(p)).exists()).sum()) if "image_path" in manifest_df.columns else 0
        raise RuntimeError(
            "No usable training data was found after validating manifest image paths. "
            f"manifest={manifest_path} total_rows={total_rows} existing_files={existing_files} "
            f"train_images={len(train_ds)} val_images={len(val_ds)}. "
            "Please rebuild data/manifest.csv with valid local image paths before training."
        )
    print(f"Balanced sampling: {'enabled' if train_sampler is not None else 'disabled'}")
    if sampler_weights is not None:
        print(
            f"Sampler weights | min={sampler_weights.min().item():.3f} "
            f"| mean={sampler_weights.mean().item():.3f} "
            f"| max={sampler_weights.max().item():.3f}"
        )

    # ── class weights ─────────────────────────────────────────────────────────
    cw = {
        "hba1c":  compute_class_weights(manifest_csv, "label_hba1c"),
        "kidney": compute_class_weights(manifest_csv, "label_kidney"),
        "multi":  compute_class_weights(manifest_csv, "label_multi"),
    }
    task_stats = compute_task_class_stats(manifest_csv, split="train")
    for task in ALL_TASKS:
        stats = task_stats[task]
        print(
            f"Train labels | {task:7s} | n_valid={stats['n_valid']} "
            f"| counts={stats['counts']}"
        )
    active_tasks = [task for task in requested_tasks if cw.get(task) is not None]
    if not active_tasks:
        raise RuntimeError(
            "No requested task is trainable under the current manifest. "
            "Each selected task needs at least two classes in the train split."
        )
    print(f"Active tasks for training: {', '.join(active_tasks)}")

    # ── model ─────────────────────────────────────────────────────────────────
    model     = MultiTaskFundusModel(backbone=backbone).to(device)
    criterion = MultiTaskLoss(class_weights=cw, task_lambdas=task_lambdas, active_tasks=active_tasks)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler    = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # ── training loop ─────────────────────────────────────────────────────────
    best_auc     = 0.0
    best_epoch   = 0
    patience_cnt = 0
    history      = []
    epoch_times  = []

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_tl = train_one_epoch(model, train_ld, optimizer,
                                          criterion, device, scaler,
                                          epoch=epoch, num_epochs=num_epochs)
        val_metrics    = evaluate_model(model, val_ld, device, split_name="val", tasks=active_tasks)
        scheduler.step()

        val_aucs = [val_metrics[t]["AUC"] for t in active_tasks if not np.isnan(val_metrics[t]["AUC"])]
        mean_auc = float(np.mean(val_aucs)) if val_aucs else float("nan")
        dt       = time.time() - t0
        epoch_times.append(dt)
        mean_epoch_time = float(np.mean(epoch_times))
        remaining_epochs = num_epochs - epoch
        remaining_eta = mean_epoch_time * remaining_epochs
        total_elapsed = time.time() - train_start_time

        log_row = {"epoch": epoch, "train_loss": round(tr_loss, 4),
                   "val_mean_auc": round(mean_auc, 4),
                   **{f"val_{t}_auc": round(val_metrics[t]["AUC"], 4)
                      for t in ALL_TASKS
                      if not np.isnan(val_metrics[t]["AUC"])}}
        history.append(log_row)

        metric_parts = []
        for task in ALL_TASKS:
            val_auc = val_metrics[task]["AUC"]
            label = f"{task}={val_auc:.3f}" if not np.isnan(val_auc) else f"{task}=N/A"
            metric_parts.append(label)
        print(f"Ep {epoch:03d}/{num_epochs} | loss={tr_loss:.4f} | "
              f"val AUC {' '.join(metric_parts)} | "
              f"mean={mean_auc:.3f} | progress={epoch / num_epochs * 100:5.1f}% "
              f"| epoch={_format_duration(dt)} "
              f"| avg/epoch={_format_duration(mean_epoch_time)} "
              f"| remaining={_format_duration(remaining_eta)} "
              f"| total_elapsed={_format_duration(total_elapsed)}")

        if mean_auc > best_auc:
            best_auc     = mean_auc
            best_epoch   = epoch
            patience_cnt = 0
            ckpt_path    = model_dir / f"{backbone}_best.pt"
            torch.save({"epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_metrics": val_metrics,
                        "best_auc": best_auc,
                        "saved_at": _format_timestamp()}, str(ckpt_path))
            print(
                f"  Best update | epoch={best_epoch} | best_auc={best_auc:.3f} "
                f"| total_elapsed={_format_duration(total_elapsed)}"
            )
            print(f"  ✓ Saved best model → {ckpt_path}")
        else:
            patience_cnt += 1
            if patience > 0 and patience_cnt >= patience:
                print(
                    f"  Training stop summary | epoch={epoch} | patience={patience} "
                    f"| total_elapsed={_format_duration(total_elapsed)}"
                )
                print(f"  Early stopping at epoch {epoch} (patience={patience})")
                break

    # ── save log ──────────────────────────────────────────────────────────────
    log_df = pd.DataFrame(history)
    log_df.to_csv(log_dir / f"{backbone}_training_log.csv", index=False)
    total_training_time = time.time() - train_start_time
    print(f"{'-'*60}")
    print(
        f"Training complete | backbone={backbone} | best_epoch={best_epoch} "
        f"| best_auc={best_auc:.3f} | total_time={_format_duration(total_training_time)} "
        f"| finished_at={_format_timestamp()}"
    )
    print(f"{'-'*60}")

    return best_auc, str(model_dir / f"{backbone}_best.pt")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",   default="data/manifest.csv")
    parser.add_argument("--backbone",   default="resnet50",
                        choices=["resnet50","efficientnet_b3","convnext_tiny"])
    parser.add_argument("--img_size",   type=int,   default=224)
    parser.add_argument("--batch_size", type=int,   default=16)
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--tasks",      type=str,   default="hba1c,kidney,multi",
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
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    train(
        manifest_csv = args.manifest,
        backbone     = args.backbone,
        img_size     = args.img_size,
        batch_size   = args.batch_size,
        num_epochs   = args.epochs,
        lr           = args.lr,
        patience     = args.patience,
        balanced_sampling = not args.no_balanced_sampling,
        task_lambdas = {
            "hba1c": args.hba1c_lambda,
            "kidney": args.kidney_lambda,
            "multi": args.multi_lambda,
        },
        tasks        = args.tasks,
        output_dir   = args.output_dir,
    )
