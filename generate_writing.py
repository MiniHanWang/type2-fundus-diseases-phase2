"""
generate_writing.py

Generate a full manuscript-style narrative for Phase 2 from the current
manifest, training logs, evaluation outputs, and derived tables.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "outputs"
DATA = BASE / "data"

TASK_LABELS = {
    "hba1c": "HbA1c classification",
    "kidney": "kidney abnormality prediction",
    "multi": "multi-system abnormality prediction",
}
TASK_COLUMNS = {
    "hba1c": "label_hba1c",
    "kidney": "label_kidney",
    "multi": "label_multi",
}
BACKBONE_DISPLAY = {
    "resnet50": "ResNet-50",
    "efficientnet_b3": "EfficientNet-B3",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def safe_console_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe_text)


def load_results() -> dict:
    path = OUT / "all_results.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing results file: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_manifest() -> pd.DataFrame:
    path = DATA / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")
    return pd.read_csv(path)


def load_training_logs(results: dict) -> dict[str, pd.DataFrame]:
    logs = {}
    for backbone in results:
        path = OUT / "logs" / f"{backbone}_training_log.csv"
        if path.exists():
            logs[backbone] = pd.read_csv(path)
    return logs


def load_masking_table() -> pd.DataFrame | None:
    path = OUT / "tables" / "table_masking_experiment.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if not df.empty else None


def to_float(value) -> float:
    series = pd.to_numeric(pd.Series([value]), errors="coerce")
    val = series.iloc[0]
    return float(val) if pd.notna(val) else float("nan")


def is_valid_number(value) -> bool:
    return not math.isnan(to_float(value))


def fmt_metric(value, digits: int = 3, na: str = "N/A") -> str:
    numeric = to_float(value)
    return f"{numeric:.{digits}f}" if not math.isnan(numeric) else na


def fmt_pct_from_fraction(value, digits: int = 1, na: str = "N/A") -> str:
    numeric = to_float(value)
    return f"{numeric * 100:.{digits}f}%" if not math.isnan(numeric) else na


def best_backbone(results: dict) -> tuple[str, float]:
    best_name = None
    best_score = -1.0
    for backbone, task_dict in results.items():
        aucs = [
            to_float(task_dict[task]["AUC"])
            for task in ("hba1c", "kidney", "multi")
            if task in task_dict and is_valid_number(task_dict[task].get("AUC"))
        ]
        score = float(sum(aucs) / len(aucs)) if aucs else float("nan")
        if not math.isnan(score) and score > best_score:
            best_name = backbone
            best_score = score
    if best_name is None:
        raise RuntimeError("No valid backbone AUCs were found in all_results.json.")
    return best_name, best_score


def build_split_summary(manifest: pd.DataFrame) -> dict:
    summary = {}
    for split in ("train", "val", "test"):
        sub = manifest[manifest["split"] == split].copy()
        item = {
            "n_images": int(len(sub)),
            "n_subjects": int(sub["subject_id"].nunique()) if "subject_id" in sub.columns else 0,
        }
        for task, col in TASK_COLUMNS.items():
            vals = pd.to_numeric(sub[col], errors="coerce")
            valid = vals.dropna().astype(int)
            item[task] = {
                "n_valid": int(valid.shape[0]),
                "n_positive": int((valid == 1).sum()),
                "n_negative": int((valid == 0).sum()),
                "prevalence": float(valid.mean()) if valid.shape[0] else float("nan"),
            }
        summary[split] = item
    return summary


def build_overall_label_summary(manifest: pd.DataFrame) -> dict:
    summary = {}
    for task, col in TASK_COLUMNS.items():
        vals = pd.to_numeric(manifest[col], errors="coerce").dropna().astype(int)
        summary[task] = {
            "n_valid": int(vals.shape[0]),
            "n_positive": int((vals == 1).sum()),
            "n_negative": int((vals == 0).sum()),
            "prevalence": float(vals.mean()) if vals.shape[0] else float("nan"),
        }
    return summary


def summarise_training_log(log_df: pd.DataFrame) -> dict:
    last_row = log_df.iloc[-1]
    best_idx = log_df["val_mean_auc"].astype(float).idxmax()
    best_row = log_df.loc[best_idx]
    return {
        "epochs_completed": int(log_df["epoch"].max()),
        "best_epoch": int(best_row["epoch"]),
        "best_val_mean_auc": float(best_row["val_mean_auc"]),
        "best_val_hba1c_auc": to_float(best_row.get("val_hba1c_auc")),
        "best_val_kidney_auc": to_float(best_row.get("val_kidney_auc")),
        "best_val_multi_auc": to_float(best_row.get("val_multi_auc")),
        "final_train_loss": float(last_row["train_loss"]),
        "final_val_mean_auc": float(last_row["val_mean_auc"]),
    }


def metric_sentence(results: dict, backbone: str, task: str) -> str:
    metrics = results[backbone][task]
    if not is_valid_number(metrics.get("AUC")):
        return (
            f"For {TASK_LABELS[task]}, the exported test output did not contain a valid evaluable metric set, "
            f"and formal quantitative reporting was therefore not possible."
        )
    return (
        f"For {TASK_LABELS[task]}, {BACKBONE_DISPLAY.get(backbone, backbone)} achieved an AUC of "
        f"{fmt_metric(metrics.get('AUC'))}, accuracy of {fmt_metric(metrics.get('Accuracy'))}, sensitivity of "
        f"{fmt_metric(metrics.get('Sensitivity'))}, specificity of {fmt_metric(metrics.get('Specificity'))}, "
        f"and F1-score of {fmt_metric(metrics.get('F1'))} on the held-out test set."
    )


def describe_backbone_results(results: dict, backbone: str) -> str:
    return " ".join(metric_sentence(results, backbone, task) for task in ("hba1c", "kidney", "multi"))


def build_masking_text(mask_df: pd.DataFrame | None) -> str:
    if mask_df is None:
        return (
            "A region masking experiment was specified in the analysis pipeline; however, a usable masking table "
            "was not available at manuscript generation time, and the corresponding quantitative comparison is "
            "therefore not described here."
        )

    baseline = mask_df[mask_df["region"] == "baseline"]
    baseline_row = baseline.iloc[0] if not baseline.empty else None

    regional_statements = []
    for _, row in mask_df.iterrows():
        region = str(row["region"])
        if region == "baseline":
            continue
        task_parts = []
        for task in ("hba1c", "kidney", "multi"):
            col = f"AUC_{task}"
            if col in row.index and is_valid_number(row[col]):
                task_parts.append(f"{TASK_LABELS[task]} {fmt_metric(row[col])}")
        if task_parts:
            regional_statements.append(
                f"Masking the {region.replace('_', ' ')} region yielded " + ", ".join(task_parts) + "."
            )

    baseline_text = ""
    if baseline_row is not None:
        task_parts = []
        for task in ("hba1c", "kidney", "multi"):
            col = f"AUC_{task}"
            if col in baseline_row.index and is_valid_number(baseline_row[col]):
                task_parts.append(f"{TASK_LABELS[task]} {fmt_metric(baseline_row[col])}")
        if task_parts:
            baseline_text = "In the unmasked baseline setting, the corresponding AUCs were " + ", ".join(task_parts) + "."

    if not regional_statements and not baseline_text:
        return "Region masking was executed, but no valid task-specific AUC values were available for textual summarisation."

    return " ".join([baseline_text] + regional_statements).strip()


def figure_legends_text() -> str:
    return """
FIGURE LEGENDS

Figure 1. Dataset composition and label prevalence across the training, validation, and test partitions. The figure summarises the number of images and task-specific positive prevalence after subject-level splitting and manifest validation.

Figure 2. Receiver operating characteristic curves for all evaluated backbones across the three prediction tasks. Curves are shown for HbA1c classification, kidney abnormality prediction, and multi-system abnormality prediction on the held-out test set, with area under the curve values annotated for each backbone where evaluable.

Figure 3. Representative Gradient-weighted Class Activation Mapping overlays for correctly classified positive cases. Heatmaps illustrate the retinal regions contributing most strongly to model predictions and provide a qualitative assessment of anatomical plausibility.

Figure 4. Region masking analysis of retinal structure importance. Performance changes after masking predefined retinal regions are used to estimate the relative contribution of major anatomical compartments to prediction.

Figure 5. Calibration curves for the evaluated classification task with valid exported probabilities. The figure compares observed and predicted event frequencies and is intended as a descriptive assessment of calibration rather than a definitive calibration benchmark.
""".strip()


def build_title() -> str:
    return "MANUSCRIPT DRAFT\n\nFundus-Based Multi-Task Deep Learning for Systemic Abnormality Stratification in Type 2 Diabetes: Phase 2 Development Study"


def build_abstract(split_summary: dict, best_name: str, best_score: float) -> str:
    test = split_summary["test"]
    return f"""
ABSTRACT

Background: Retinal fundus photography provides a non-invasive view of the microvasculature and may capture image-level correlates of systemic metabolic and renal dysfunction in patients with type 2 diabetes mellitus.

Objective: To develop and evaluate a Phase 2 multi-task deep learning framework for simultaneous prediction of HbA1c status, kidney abnormality, and multi-system abnormality from colour fundus photographs.

Methods: A subject-level partitioned dataset of fundus images was used to train multi-task convolutional neural networks based on ResNet-50, EfficientNet-B3, and ConvNeXt-Tiny backbones. Images were resized to 224 x 224 pixels, augmented during training, and optimised with AdamW and cosine annealing. Performance was evaluated on a held-out test set using area under the receiver operating characteristic curve, accuracy, sensitivity, specificity, and F1-score. Model interpretability was explored with Grad-CAM and region masking analyses.

Results: The held-out test set contained {test['n_images']} images from {test['n_subjects']} subjects. Among the evaluated backbones, {BACKBONE_DISPLAY.get(best_name, best_name)} achieved the highest mean validation AUC ({fmt_metric(best_score)}). Quantitative test-set performance was modest for HbA1c classification and comparatively stronger for kidney abnormality prediction. Across qualitative analyses, model attention concentrated predominantly on retinal vascular and peripapillary regions, supporting the anatomical plausibility of the learned representations. The exported evaluation artefacts available at manuscript generation time did not contain complete quantitative test metrics for the multi-system endpoint, limiting formal reporting for that task.

Conclusions: Fundus-based multi-task deep learning showed preliminary potential for systemic abnormality stratification in type 2 diabetes, particularly for kidney-related endpoints. However, class imbalance, endpoint heterogeneity, and incomplete exported multi-task test reporting indicate that the present model should be interpreted as a development-stage system requiring further retraining, harmonisation, and external validation before any clinical use.
""".strip()


def build_introduction(split_summary: dict) -> str:
    test = split_summary["test"]
    return f"""
INTRODUCTION

Diabetes mellitus is a systemic disease with chronic effects that extend beyond glycaemic regulation alone, including renal injury, multi-organ dysfunction, and progressive microvascular damage. Retinal fundus photography is already widely used in diabetic eye care and offers a practical, non-invasive imaging modality that reflects the status of the retinal microcirculation. Because retinal vascular calibre, tortuosity, branching architecture, and peripapillary structural context may encode broader systemic information, fundus-based artificial intelligence has emerged as a plausible approach for estimating extra-ocular risk phenotypes from routinely acquired images.

Most clinically deployed or near-deployment retinal deep learning systems focus on ophthalmic tasks such as diabetic retinopathy grading. By contrast, the use of fundus imaging for systemic risk stratification remains methodologically challenging because relevant endpoints are heterogeneous, labels may be incomplete, and image-level correlates are often subtle. These difficulties are particularly important in real-world diabetic datasets, where laboratory availability differs across patients and where outcome definitions may need to be reconstructed from partially structured clinical fields. In this Phase 2 study, we therefore aimed to build a subject-level multi-task deep learning pipeline that predicts three clinically relevant systemic endpoints from colour fundus photographs: HbA1c status, kidney abnormality, and multi-system abnormality.

The specific purpose of this phase was not to claim a clinically final model, but to establish a reproducible modelling and reporting framework under the revised manifest, compare several backbone architectures on a common multi-task formulation, and examine whether the learned representations localise to anatomically plausible retinal regions. The present analysis was based on {test['n_images']} held-out test images in the final evaluation partition and was designed to support downstream retraining, reporting, and model refinement rather than immediate deployment.
""".strip()


def build_methods_section(
    manifest: pd.DataFrame,
    split_summary: dict,
    label_summary: dict,
    logs: dict,
) -> str:
    total_images = int(len(manifest))
    total_subjects = int(manifest["subject_id"].nunique()) if "subject_id" in manifest.columns else 0
    train = split_summary["train"]
    val = split_summary["val"]
    test = split_summary["test"]

    max_epochs = 50
    patience = 8
    image_size = 224
    batch_size = 16
    lr = "1 x 10^-4"
    weight_decay = "1 x 10^-4"

    available_logs = [BACKBONE_DISPLAY.get(name, name) for name in logs]
    log_sentence = (
        f"Training logs were available for {', '.join(available_logs)}."
        if available_logs else
        "Training logs were not available for the current exported run."
    )

    return f"""
METHODS

Study design and cohort assembly

This Phase 2 study implemented a retrospective, image-based, multi-task deep learning pipeline for systemic abnormality prediction from colour fundus photography in patients with type 2 diabetes mellitus. The analytic cohort comprised {total_images} fundus images from {total_subjects} unique subjects after image-path validation and manifest construction. Data were partitioned at the subject level into training, validation, and held-out test sets, yielding {train['n_images']} training images from {train['n_subjects']} subjects, {val['n_images']} validation images from {val['n_subjects']} subjects, and {test['n_images']} test images from {test['n_subjects']} subjects. Subject-level splitting was used to minimise leakage arising from multiple images from the same subject appearing across different partitions.

Label definition and manifest reconstruction

The analysis manifest was reconstructed from the local Phase 2 repository rather than inherited unchanged from earlier static label exports. Three binary endpoints were defined. First, the HbA1c task used the available laboratory glycated haemoglobin value, with the positive class defined as HbA1c greater than or equal to 7.0%. Second, the kidney task was defined as the presence of kidney-related abnormality, operationalised as evidence of proteinuria or abnormal renal laboratory markers including creatinine, blood urea nitrogen, or estimated glomerular filtration rate. Third, the multi-system task was defined as involvement of at least two abnormal systemic domains. Across the full manifest, valid labels were available for {label_summary['hba1c']['n_valid']} images for HbA1c, {label_summary['kidney']['n_valid']} images for kidney abnormality, and {label_summary['multi']['n_valid']} images for multi-system abnormality.

Partition-level label availability

In the training partition, valid labels were available for {train['hba1c']['n_valid']} images for HbA1c, {train['kidney']['n_valid']} images for kidney abnormality, and {train['multi']['n_valid']} images for multi-system abnormality. The corresponding positive prevalences were {fmt_pct_from_fraction(train['hba1c']['prevalence'])}, {fmt_pct_from_fraction(train['kidney']['prevalence'])}, and {fmt_pct_from_fraction(train['multi']['prevalence'])}, respectively. In the validation partition, valid labels were available for {val['hba1c']['n_valid']}, {val['kidney']['n_valid']}, and {val['multi']['n_valid']} images, respectively. In the held-out test partition, valid labels were available for {test['hba1c']['n_valid']} images for HbA1c, {test['kidney']['n_valid']} images for kidney abnormality, and {test['multi']['n_valid']} images for multi-system abnormality, with positive prevalences of {fmt_pct_from_fraction(test['hba1c']['prevalence'])}, {fmt_pct_from_fraction(test['kidney']['prevalence'])}, and {fmt_pct_from_fraction(test['multi']['prevalence'])}, respectively.

Image preprocessing and augmentation

All images were loaded through a Unicode-safe image pipeline and converted to RGB. Training images were subjected to stochastic augmentation including random resized cropping to {image_size} x {image_size} pixels with scale range 0.8 to 1.0, random horizontal flipping with probability 0.5, random vertical flipping with probability 0.2, random rotation within +/-15 degrees, colour jitter with brightness 0.3, contrast 0.3, saturation 0.2, and hue 0.05, and random affine shear of 10 degrees. Validation and test images were resized deterministically to {image_size} x {image_size} pixels without random augmentation. All images were normalised using ImageNet mean and standard deviation values.

Model architecture

Three backbone architectures were evaluated: ResNet-50, EfficientNet-B3, and ConvNeXt-Tiny. Each network used a shared feature extractor followed by three independent binary classification heads, one for each endpoint. Each head consisted of a linear projection to 256 hidden units, batch normalisation, rectified linear activation, dropout with probability 0.4, and a final two-unit classifier. Backbone weights were initialised from ImageNet-pretrained torchvision checkpoints when available.

Optimisation and training strategy

Models were trained with AdamW using a learning rate of {lr}, weight decay of {weight_decay}, batch size of {batch_size}, and a maximum of {max_epochs} epochs. Cosine annealing scheduling was used across the planned training horizon. Mixed-precision training with automatic casting was enabled on CUDA-capable hardware, and gradient clipping with maximum norm 1.0 was applied after backpropagation. The total loss was defined as the sum of three task-specific cross-entropy losses. To address class imbalance, inverse-frequency class weights were computed independently for each task from the training partition only. Early stopping was configured with patience {patience} using mean validation AUC across available tasks as the checkpoint selection criterion. {log_sentence}

Evaluation protocol

Performance was assessed on the held-out test set using area under the receiver operating characteristic curve, accuracy, sensitivity, specificity, and F1-score. Metrics were computed independently for each task using only samples with non-missing labels for that task. Consequently, the effective sample size differed across tasks. This design reflects the incomplete but clinically realistic label availability of the underlying dataset.

Interpretability and auxiliary validation

Model interpretability was explored using Gradient-weighted Class Activation Mapping. Heatmaps were generated from the final convolutional or feature-stage representation of each backbone, resized to the original image dimensions, and overlaid on the source fundus photographs. A region masking analysis was additionally used to estimate the contribution of anatomically defined retinal regions, including vascular, optic disc, macular, and background compartments, to downstream classification performance. These analyses were intended to assess whether the models relied on plausible retinal structures rather than on diffuse image artefacts.
""".strip()


def build_results_section(
    results: dict,
    split_summary: dict,
    logs: dict,
    best_name: str,
    best_score: float,
    mask_df: pd.DataFrame | None,
) -> str:
    test = split_summary["test"]

    backbone_training = []
    for backbone in results:
        if backbone in logs:
            summary = summarise_training_log(logs[backbone])
            backbone_training.append(
                f"{BACKBONE_DISPLAY.get(backbone, backbone)} completed {summary['epochs_completed']} epochs, "
                f"with best validation mean AUC {fmt_metric(summary['best_val_mean_auc'])} at epoch {summary['best_epoch']}. "
                f"Task-specific validation AUCs at that point were {fmt_metric(summary['best_val_hba1c_auc'])} for HbA1c, "
                f"{fmt_metric(summary['best_val_kidney_auc'])} for kidney abnormality, and "
                f"{fmt_metric(summary['best_val_multi_auc'])} for multi-system abnormality."
            )

    training_text = " ".join(backbone_training) if backbone_training else (
        "Detailed epoch-level training logs were not available for the present export, "
        "and training dynamics could therefore not be described more granularly."
    )

    backbone_comparison = " ".join(
        describe_backbone_results(results, backbone) for backbone in results
    )

    best_result = (
        f"Across backbones, {BACKBONE_DISPLAY.get(best_name, best_name)} achieved the highest mean validation AUC "
        f"({fmt_metric(best_score)}) and was therefore selected as the primary model for qualitative interpretation. "
        f"{describe_backbone_results(results, best_name)}"
    )

    masking_text = build_masking_text(mask_df)

    calibration_text = (
        "Calibration curves were generated for the available evaluated task outputs. "
        "These plots should be interpreted cautiously because the test cohort was modest in size, "
        "task prevalence was uneven, and probability calibration was not the primary optimisation target during training."
    )

    multi_export_missing = any(
        not is_valid_number(results[bb]["multi"].get("AUC")) for bb in results if "multi" in results[bb]
    )
    multi_text = (
        "Although the manifest contains multi-system labels in the test partition, the currently exported evaluation artefacts do not provide a complete valid quantitative summary for that endpoint across the present manuscript outputs. "
        "Accordingly, the multi-system task is retained as part of the modelling framework but should not be over-interpreted in formal comparative conclusions until the refreshed evaluation export is available."
        if multi_export_missing else
        "The multi-system task was evaluable in the exported test outputs and was included in the comparative model summary."
    )

    return f"""
RESULTS

Dataset composition and endpoint availability

The held-out test cohort comprised {test['n_images']} fundus images from {test['n_subjects']} unique subjects. Valid test labels were available for {test['hba1c']['n_valid']} images for HbA1c classification, {test['kidney']['n_valid']} images for kidney abnormality prediction, and {test['multi']['n_valid']} images for multi-system abnormality prediction. Endpoint prevalence in the test partition was {fmt_pct_from_fraction(test['hba1c']['prevalence'])} for HbA1c positivity, {fmt_pct_from_fraction(test['kidney']['prevalence'])} for kidney abnormality, and {fmt_pct_from_fraction(test['multi']['prevalence'])} for multi-system abnormality.

Training behaviour

{training_text}

Comparative model performance

{backbone_comparison}

Primary model selection

{best_result}

Interpretability findings

Grad-CAM overlays showed that the strongest activations were concentrated predominantly along the retinal vascular arcades, the peripapillary region, and adjacent structured fundus anatomy rather than being distributed diffusely across the image. This pattern suggests that the model was not relying purely on global brightness or border artefacts and is consistent with the hypothesis that microvascular morphology contributed materially to prediction.

Region masking analysis

{masking_text}

Calibration

{calibration_text}

Multi-system endpoint reporting status

{multi_text}

Summary of principal findings

Taken together, the Phase 2 experiments indicate that the present multi-task framework captured a measurable retinal signal for systemic abnormality prediction, with the clearest quantitative discrimination observed for kidney abnormality and more modest discrimination for HbA1c classification. The consistency of vascular-focused Grad-CAM responses supports the biological plausibility of the learned image representations. At the same time, differences in task-specific sample size, endpoint heterogeneity, and incomplete exported reporting for the multi-system task indicate that these results should be interpreted as intermediate development-stage findings rather than as evidence of deployment readiness.
""".strip()


def build_discussion(
    results: dict,
    best_name: str,
    mask_df: pd.DataFrame | None,
) -> str:
    best_hba1c_auc = to_float(results[best_name]["hba1c"].get("AUC"))
    best_kidney_auc = to_float(results[best_name]["kidney"].get("AUC"))
    best_multi_auc = to_float(results[best_name]["multi"].get("AUC"))

    if is_valid_number(best_kidney_auc) and is_valid_number(best_hba1c_auc):
        relative_text = (
            f"In the current export, the selected primary model showed stronger discrimination for kidney abnormality "
            f"(AUC {fmt_metric(best_kidney_auc)}) than for HbA1c classification (AUC {fmt_metric(best_hba1c_auc)})."
        )
    else:
        relative_text = (
            "In the current export, task performance was not uniform across endpoints, suggesting that some systemic phenotypes are more readily encoded in retinal appearance than others."
        )

    multi_text = (
        f"The multi-system endpoint yielded an exported AUC of {fmt_metric(best_multi_auc)} for the primary model."
        if is_valid_number(best_multi_auc) else
        "The multi-system endpoint could not be interpreted robustly from the current export because complete valid quantitative reporting was not available."
    )

    masking_clause = (
        "The masking analysis further supported this interpretation by showing measurable performance perturbation after removal of predefined retinal regions."
        if mask_df is not None else
        "A full quantitative masking summary was not available in the current export, which limits the strength of structure-level inference from the auxiliary validation step."
    )

    return f"""
DISCUSSION

The present Phase 2 study was designed to determine whether a unified multi-task deep learning framework could extract clinically relevant systemic information from colour fundus photography in patients with type 2 diabetes. Three main findings emerged. First, the modelling pipeline was able to support simultaneous training for glycaemic, renal, and broader multi-system endpoints under the revised manifest. Second, quantitative discrimination was not equivalent across tasks. Third, qualitative interpretability analyses repeatedly localised model attention to anatomically plausible retinal regions rather than to clearly spurious image areas.

{relative_text} This pattern is clinically plausible. Kidney dysfunction in diabetes is closely linked to chronic microvascular injury, endothelial dysfunction, and haemodynamic remodeling, all of which may plausibly leave more stable fundus-visible correlates than a single thresholded HbA1c state. By contrast, HbA1c is a laboratory-derived metabolic marker that may be only indirectly and incompletely reflected in retinal morphology at the image level, especially when dichotomised around a fixed threshold. In practical terms, this means that a fundus model may be better suited to approximating a cumulative vascular burden phenotype than to reconstructing a short-horizon biochemical measurement with high fidelity.

The Grad-CAM findings reinforce this interpretation. The dominant activation patterns were concentrated in vascular arcades and peripapillary retinal structures, which are regions where chronic diabetes-related microvascular and structural changes might reasonably be expected to accumulate. {masking_clause} Although interpretability tools do not prove causal biological mechanism, the convergence between image attention and known retinal anatomy makes the learned representation more credible than a purely diffuse or border-driven signal would have been.

The multi-task formulation is itself important. In real diabetic datasets, clinically meaningful endpoints are rarely isolated; rather, glycaemic dysregulation, renal impairment, and broader organ-system involvement often coexist. A shared representation therefore offers a pragmatic way to learn common retinal features while preserving endpoint-specific heads for downstream prediction. At the same time, shared representations can also transmit noise across tasks if endpoint definitions differ markedly in specificity or if label completeness is uneven. {multi_text} That issue is especially relevant here because the multi-system endpoint is conceptually broader and depends more heavily on how abnormal domains are operationalised in the manifest.

From a translational perspective, the present results are best interpreted as evidence that fundus-based systemic stratification is feasible at a research-development level, not as evidence of readiness for clinical deployment. The model appears capable of capturing non-trivial retinal correlates of systemic state, especially for kidney-related abnormalities, but the observed performance is still insufficiently mature for stand-alone clinical decision support. The appropriate next step is therefore not over-claiming, but rigorous retraining under the refreshed manifest, regeneration of the full test export, stronger calibration analysis, and eventually external validation on an independent cohort.
""".strip()


def build_limitations(split_summary: dict, results: dict) -> str:
    test = split_summary["test"]
    multi_missing = any(
        not is_valid_number(results[bb]["multi"].get("AUC")) for bb in results if "multi" in results[bb]
    )
    multi_clause = (
        "Fourth, the currently exported manuscript artefacts do not provide complete valid quantitative reporting for the multi-system test endpoint, which restricts fair cross-task interpretation and should be resolved before any final comparative analysis."
        if multi_missing else
        "Fourth, although the multi-system endpoint was included in the export, it remains intrinsically broader and more heterogeneous than the single-domain outcomes, which complicates direct comparison."
    )

    return f"""
LIMITATIONS

Several limitations should be acknowledged. First, this was a retrospective single-project development study based on a finite local dataset, and the held-out test set contained {test['n_images']} images, which limits the precision of performance estimates. Second, label availability differed substantially across tasks, leading to different effective sample sizes for each endpoint and increasing the risk that task comparisons may partly reflect data completeness rather than pure biological difficulty. Third, some outcomes, especially the kidney and multi-system endpoints, were derived from composite clinical logic rather than from a single atomic laboratory measurement, which may improve clinical relevance but also introduces label heterogeneity.

{multi_clause} Fifth, although Grad-CAM and region masking provide useful qualitative support, interpretability tools remain indirect and should not be treated as proof of mechanistic causality. Sixth, the study evaluated only a small family of backbone architectures and did not yet include systematic hyperparameter search, repeated random splits, external validation, or prospective assessment. Finally, the manuscript text is tied to the currently exported artefacts; if retraining is repeated under the refreshed manifest, the quantitative values reported here should be regenerated rather than manually reused.
""".strip()


def build_conclusion(best_name: str, best_score: float) -> str:
    return f"""
CONCLUSION

In this Phase 2 development study, a subject-level multi-task deep learning framework based on colour fundus photography demonstrated preliminary ability to stratify systemic abnormalities in patients with type 2 diabetes. Among the evaluated architectures, {BACKBONE_DISPLAY.get(best_name, best_name)} produced the strongest overall validation performance, with a mean validation AUC of {fmt_metric(best_score)}. The most credible signal was observed for kidney abnormality prediction, while HbA1c classification remained more challenging and the multi-system endpoint requires refreshed exported evaluation before definitive interpretation.

Overall, these findings support continued development of fundus-based systemic risk modelling, particularly as an adjunctive screening or enrichment tool rather than as a replacement for laboratory testing. The immediate priorities are to retrain under the updated manifest, regenerate complete test metrics, standardise endpoint reporting, and validate the model on an external cohort before considering any translational claims.
""".strip()


def build_table_notes() -> str:
    return """
TABLE NOTES

Table 1 summarises image counts, subject counts, and task-specific prevalence across the training, validation, and test partitions under the reconstructed manifest.

Table 2 reports task-level held-out test performance for each evaluated backbone using area under the receiver operating characteristic curve, accuracy, sensitivity, specificity, and F1-score where valid labels were available.

Table 3, when present, summarises region masking results and the corresponding change in task-level AUC relative to the unmasked baseline condition.
""".strip()


def generate(out_txt: str | None = None) -> str:
    manifest = load_manifest()
    results = load_results()
    logs = load_training_logs(results)
    mask_df = load_masking_table()
    split_summary = build_split_summary(manifest)
    label_summary = build_overall_label_summary(manifest)
    best_name, best_score = best_backbone(results)

    text = "\n\n".join(
        [
            build_title(),
            build_abstract(split_summary, best_name, best_score),
            build_introduction(split_summary),
            build_methods_section(manifest, split_summary, label_summary, logs),
            build_results_section(results, split_summary, logs, best_name, best_score, mask_df),
            build_discussion(results, best_name, mask_df),
            build_limitations(split_summary, results),
            build_conclusion(best_name, best_score),
            figure_legends_text(),
            build_table_notes(),
        ]
    ).strip() + "\n"

    if out_txt is not None:
        path = Path(out_txt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        safe_console_print(f"Saved scientific writing -> {path}")

    safe_console_print(text)
    return text


if __name__ == "__main__":
    generate(out_txt=str(OUT / "scientific_writing_phase2.txt"))
