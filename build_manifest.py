"""
build_manifest.py

Rebuild the Phase 2 manifest from local clinical source files in `data/`.

Core labels:
1. label_hba1c: HbA1c >= 7.0%
2. label_kidney: any of proteinuria / abnormal creatinine / abnormal BUN / abnormal eGFR
3. label_multi: affected systems >= 2

Image inventory still comes from the image manifest when available, because it
contains validated image filenames and a patient-level split. Labels are
recomputed from the local Excel sources instead of reusing legacy targets.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
IMG_DIR = Path(r"F:\2026\眼科\糖尿病+眼底\眼底\糖尿病-眼底\图片")
OUT_CSV = DATA_DIR / "manifest.csv"

PRIMARY_IMAGE_MANIFEST = Path(
    r"F:\2026\眼科\糖尿病+眼底\眼底\糖尿病-眼底\NEW\dkd_image_manifest.csv"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FILENAME_PATTERN = re.compile(
    r"^(?P<visit>\d+)-(?P<eye>[12])[_\s]+(?P<subject_id>\d+)",
    re.IGNORECASE,
)
FLOAT_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")

NEGATIVE_URINE_PROTEIN = {
    "",
    "-",
    "±",
    "阴性",
    "neg",
    "negative",
    "normal",
    "未见异常",
}
LIPID_KEYWORDS = (
    "高脂",
    "高胆固醇",
    "高甘油三酯",
    "混合性高脂血症",
    "脂代谢",
)
INFLAMM_KEYWORDS = (
    "感染",
    "脓肿",
    "肺炎",
    "支气管炎",
    "胆囊炎",
    "尿路感染",
    "蜂窝织炎",
    "炎症",
)


def parse_filename(fname: str) -> dict:
    stem = Path(fname).stem
    match = FILENAME_PATTERN.match(stem)
    if not match:
        return {"subject_id": None, "visit": None, "eye": None}
    return {
        "subject_id": str(match.group("subject_id")),
        "visit": int(match.group("visit")),
        "eye": "R" if match.group("eye") == "1" else "L",
    }


def normalize_subject_id(value) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return str(int(float(value)))
        except (TypeError, ValueError, OverflowError):
            return None

    text = str(value).strip()
    if not text:
        return None

    numeric = parse_numeric(text)
    if pd.notna(numeric):
        try:
            return str(int(float(numeric)))
        except (TypeError, ValueError, OverflowError):
            pass

    match = re.search(r"#(\d+)$", text)
    if match:
        return str(int(match.group(1)))

    match = re.search(r"(\d+)", text)
    if match:
        return str(int(match.group(1)))
    return None


def normalize_visit_date(value) -> str | None:
    if pd.isna(value):
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.strftime("%Y-%m-%d")


def normalize_image_path(path_str: str) -> str:
    path = Path(str(path_str))
    if path.exists():
        return str(path)

    candidate = IMG_DIR / path.name
    if candidate.exists():
        return str(candidate)

    return str(path)


def parse_numeric(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text:
        return np.nan
    match = FLOAT_PATTERN.search(text)
    if not match:
        return np.nan
    try:
        return float(match.group(0))
    except ValueError:
        return np.nan


def parse_proteinuria_flag(value) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in NEGATIVE_URINE_PROTEIN:
        return 0.0
    numeric = parse_numeric(value)
    if pd.notna(numeric):
        return float(numeric > 0)
    return 1.0


def standardize_sex(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"男", "m", "male", "1"}:
        return "M"
    if text in {"女", "f", "female", "2"}:
        return "F"
    return None


def compute_egfr_2021(scr_umol: float, age: float, sex: str | None) -> float:
    if pd.isna(scr_umol) or pd.isna(age) or sex not in {"M", "F"}:
        return np.nan
    scr_mg_dl = scr_umol / 88.4
    if sex == "F":
        kappa, alpha, sex_factor = 0.7, -0.241, 1.012
    else:
        kappa, alpha, sex_factor = 0.9, -0.302, 1.0
    ratio = scr_mg_dl / kappa
    return 142 * (min(ratio, 1) ** alpha) * (max(ratio, 1) ** -1.200) * (0.9938 ** age) * sex_factor


def first_non_null(series: pd.Series):
    valid = series.dropna()
    return valid.iloc[0] if not valid.empty else np.nan


def assign_group_splits(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    unique_subjects = df["subject_id"].dropna().astype(str).drop_duplicates()
    subject_frame = pd.DataFrame({"subject_id": unique_subjects})

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trainval_idx, test_idx = next(gss_outer.split(subject_frame, groups=subject_frame["subject_id"]))
    trainval_subjects = set(subject_frame.iloc[trainval_idx]["subject_id"])
    test_subjects = set(subject_frame.iloc[test_idx]["subject_id"])

    trainval_frame = subject_frame[subject_frame["subject_id"].isin(trainval_subjects)].reset_index(drop=True)
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.17647058823529413, random_state=42)
    train_idx, val_idx = next(gss_inner.split(trainval_frame, groups=trainval_frame["subject_id"]))
    train_subjects = set(trainval_frame.iloc[train_idx]["subject_id"])
    val_subjects = set(trainval_frame.iloc[val_idx]["subject_id"])

    df["split"] = np.where(
        df["subject_id"].isin(train_subjects),
        "train",
        np.where(df["subject_id"].isin(val_subjects), "val", "test"),
    )
    return df


def get_phase2_excel_paths() -> tuple[Path, Path]:
    files = sorted(DATA_DIR.glob("*.xlsx"))
    if len(files) < 2:
        raise FileNotFoundError("Expected clinical Excel files under data/.")

    image_xlsx = next((p for p in files if "匹配图片数据" in p.name and "已添加空腹血糖值及出院诊断" in p.name), None)
    if image_xlsx is None:
        image_xlsx = next((p for p in files if "匹配图片数据" in p.name), None)

    lab_xlsx = next((p for p in files if p.name.startswith("表一")), None)
    if image_xlsx is None or lab_xlsx is None:
        raise FileNotFoundError("Could not locate the expected Phase 2 Excel sources.")
    return image_xlsx, lab_xlsx


def load_visit_clinical_table() -> pd.DataFrame:
    image_xlsx, _ = get_phase2_excel_paths()
    df = pd.read_excel(image_xlsx, header=0).copy()

    rename_map = {
        "住院号": "subject_id_raw",
        "访视日期": "visit_date_raw",
        "性别": "sex_raw",
        "年龄": "age_raw",
        "血糖": "glucose_raw",
        "糖化血红蛋白:": "hba1c_raw",
        "出院诊断": "discharge_diagnosis",
        "疾病标签": "disease_label",
    }
    df = df[[c for c in rename_map if c in df.columns]].rename(columns=rename_map)

    df["subject_id"] = df["subject_id_raw"].map(normalize_subject_id)
    df["visit_date"] = df["visit_date_raw"].map(normalize_visit_date)
    df["sex"] = df["sex_raw"].map(standardize_sex)
    df["age"] = df["age_raw"].map(parse_numeric)
    df["glucose_value"] = df["glucose_raw"].map(parse_numeric)
    df["hba1c_value"] = df["hba1c_raw"].map(parse_numeric)

    df = df[df["subject_id"].notna() & df["visit_date"].notna()].copy()
    grouped = (
        df.groupby(["subject_id", "visit_date"], as_index=False)
        .agg(
            {
                "sex": first_non_null,
                "age": first_non_null,
                "glucose_value": first_non_null,
                "hba1c_value": first_non_null,
                "discharge_diagnosis": first_non_null,
                "disease_label": first_non_null,
            }
        )
    )
    return grouped


def load_visit_lab_table() -> pd.DataFrame:
    _, lab_xlsx = get_phase2_excel_paths()
    df = pd.read_excel(lab_xlsx, sheet_name="Sheet3").copy()

    rename_map = {
        "入院时间病案号": "admission_key",
        "Cr（肌酐）": "cr_raw",
        "BUN（尿素氮）": "bun_raw",
        "PRO(尿蛋白)": "pro_raw",
    }
    df = df[[c for c in rename_map if c in df.columns]].rename(columns=rename_map)

    key_parts = df["admission_key"].astype(str).str.extract(r"(?P<visit_date>[\d\-]+)#(?P<subject_id>\d+)")
    df["subject_id"] = key_parts["subject_id"].map(normalize_subject_id)
    df["visit_date"] = key_parts["visit_date"].map(normalize_visit_date)
    df["cr_umol_l"] = df["cr_raw"].map(parse_numeric)
    df["bun_mmol_l"] = df["bun_raw"].map(parse_numeric)
    df["proteinuria_flag"] = df["pro_raw"].map(parse_proteinuria_flag)

    df = df[df["subject_id"].notna() & df["visit_date"].notna()].copy()
    grouped = (
        df.groupby(["subject_id", "visit_date"], as_index=False)
        .agg(
            {
                "cr_umol_l": first_non_null,
                "bun_mmol_l": first_non_null,
                "proteinuria_flag": first_non_null,
            }
        )
    )
    return grouped


def contains_keyword(text: str, keywords: tuple[str, ...]) -> float:
    if pd.isna(text):
        return np.nan
    text = str(text)
    return float(any(keyword in text for keyword in keywords))


def build_from_primary_manifest() -> pd.DataFrame:
    df = pd.read_csv(PRIMARY_IMAGE_MANIFEST).copy()
    df["image_path"] = df["image_path"].map(normalize_image_path)
    df["filename"] = df["image_path"].map(lambda p: Path(str(p)).name)

    parsed = df["filename"].map(parse_filename).apply(pd.Series)
    for col in ("subject_id", "visit", "eye"):
        df[col] = parsed[col]
    df["visit_date"] = df["visit_date"].map(normalize_visit_date)
    return df


def build_from_scanned_images() -> pd.DataFrame:
    records = []
    for ext in EXTENSIONS:
        for fpath in IMG_DIR.glob(f"*{ext}"):
            records.append({**parse_filename(fpath.name), "image_path": str(fpath), "filename": fpath.name})
        for fpath in IMG_DIR.glob(f"*{ext.upper()}"):
            records.append({**parse_filename(fpath.name), "image_path": str(fpath), "filename": fpath.name})

    df = pd.DataFrame(records).drop_duplicates(subset=["image_path"])
    df = df[df["subject_id"].notna()].reset_index(drop=True)
    df["visit_date"] = np.nan
    df = assign_group_splits(df)
    return df


def attach_recomputed_labels(df: pd.DataFrame) -> pd.DataFrame:
    clinical_df = load_visit_clinical_table()
    lab_df = load_visit_lab_table()
    lab_subject_df = (
        lab_df.groupby("subject_id", as_index=False)
        .agg(
            {
                "cr_umol_l": "max",
                "bun_mmol_l": "max",
                "proteinuria_flag": "max",
            }
        )
        .rename(
            columns={
                "cr_umol_l": "cr_umol_l_subject",
                "bun_mmol_l": "bun_mmol_l_subject",
                "proteinuria_flag": "proteinuria_flag_subject",
            }
        )
    )

    df = df.merge(clinical_df, on=["subject_id", "visit_date"], how="left", suffixes=("", "_clinical"))
    df = df.merge(lab_df, on=["subject_id", "visit_date"], how="left")
    df = df.merge(lab_subject_df, on="subject_id", how="left")

    if "sex_clinical" in df.columns:
        if "sex" in df.columns:
            df["sex"] = df["sex_clinical"].combine_first(df["sex"])
        else:
            df["sex"] = df["sex_clinical"]

    if "age_clinical" in df.columns:
        if "age" in df.columns:
            df["age"] = df["age_clinical"].combine_first(df["age"])
        else:
            df["age"] = df["age_clinical"]

    for base_col in ("cr_umol_l", "bun_mmol_l", "proteinuria_flag"):
        subject_col = f"{base_col}_subject"
        if subject_col in df.columns:
            df[base_col] = df[base_col].combine_first(df[subject_col])

    df["label_hba1c"] = np.where(
        df["hba1c_value"].notna(),
        (df["hba1c_value"] >= 7.0).astype(float),
        np.nan,
    )
    df["glucose_abnormal"] = np.where(
        df["glucose_value"].notna(),
        (df["glucose_value"] >= 7.0).astype(float),
        np.nan,
    )
    df["Metabolic_flag"] = np.where(
        df[["label_hba1c", "glucose_abnormal"]].notna().any(axis=1),
        ((df["label_hba1c"].fillna(0) == 1) | (df["glucose_abnormal"].fillna(0) == 1)).astype(float),
        np.nan,
    )

    df["cr_abnormal"] = np.where(
        df["cr_umol_l"].notna(),
        np.where(
            df["sex"] == "F",
            (df["cr_umol_l"] > 97).astype(float),
            np.where(df["sex"] == "M", (df["cr_umol_l"] > 106).astype(float), np.nan),
        ),
        np.nan,
    )
    df["bun_abnormal"] = np.where(
        df["bun_mmol_l"].notna(),
        (df["bun_mmol_l"] > 7.1).astype(float),
        np.nan,
    )
    df["egfr_value"] = df.apply(
        lambda row: compute_egfr_2021(row["cr_umol_l"], row["age"], row["sex"]),
        axis=1,
    )
    df["egfr_abnormal"] = np.where(
        df["egfr_value"].notna(),
        (df["egfr_value"] < 60).astype(float),
        np.nan,
    )

    kidney_sources = ["proteinuria_flag", "cr_abnormal", "bun_abnormal", "egfr_abnormal"]
    kidney_any_data = df[kidney_sources].notna().any(axis=1)
    kidney_positive = (df[kidney_sources].fillna(0) == 1).any(axis=1)
    df["Kidney_flag"] = np.where(kidney_any_data, kidney_positive.astype(float), np.nan)
    df["label_kidney"] = df["Kidney_flag"]

    diagnosis_text = df["discharge_diagnosis"].fillna(df["disease_label"])
    df["Lipid_flag"] = diagnosis_text.map(lambda x: contains_keyword(x, LIPID_KEYWORDS))
    df["Inflamm_flag"] = diagnosis_text.map(lambda x: contains_keyword(x, INFLAMM_KEYWORDS))

    system_cols = ["Metabolic_flag", "Kidney_flag", "Lipid_flag", "Inflamm_flag"]
    df["affected_systems"] = df[system_cols].fillna(0).sum(axis=1)
    any_system_info = df[system_cols].notna().any(axis=1)
    df["label_multi"] = np.where(
        any_system_info,
        (df["affected_systems"] >= 2).astype(float),
        np.nan,
    )

    df["target_kidney"] = df["label_kidney"]
    df["target_metabolic"] = df["Metabolic_flag"]
    df["target_multi"] = df["label_multi"]
    return df


def summarize_labels(df: pd.DataFrame) -> None:
    for col in ("label_hba1c", "label_kidney", "label_multi"):
        valid = pd.to_numeric(df[col], errors="coerce")
        print(f"{col}: non-null={int(valid.notna().sum())} | distribution:")
        print(valid.value_counts(dropna=False).to_string())


def main() -> None:
    if PRIMARY_IMAGE_MANIFEST.exists():
        print(f"Using image inventory from: {PRIMARY_IMAGE_MANIFEST}")
        df = build_from_primary_manifest()
    else:
        print("Primary image manifest not found. Falling back to image-folder scan.")
        df = build_from_scanned_images()

    if "split" not in df.columns:
        df = assign_group_splits(df)

    df = df[df["subject_id"].notna()].copy()
    df = attach_recomputed_labels(df)
    df = df[df["image_path"].map(lambda p: Path(str(p)).exists())].reset_index(drop=True)

    if "split" not in df.columns or df["split"].isna().all():
        df = assign_group_splits(df)

    keep_cols = [
        "subject_id",
        "visit",
        "eye",
        "visit_date",
        "image_path",
        "filename",
        "split",
        "sex",
        "age",
        "glucose_value",
        "hba1c_value",
        "cr_umol_l",
        "bun_mmol_l",
        "proteinuria_flag",
        "egfr_value",
        "Kidney_flag",
        "Metabolic_flag",
        "Lipid_flag",
        "Inflamm_flag",
        "affected_systems",
        "target_multi",
        "target_kidney",
        "target_metabolic",
        "label_hba1c",
        "label_kidney",
        "label_multi",
        "discharge_diagnosis",
        "disease_label",
    ]
    keep_cols = [col for col in keep_cols if col in df.columns]
    df = df[keep_cols].copy()

    print(f"Manifest rows after path validation: {len(df)}")
    print(f"Unique subjects: {df['subject_id'].nunique()}")
    print("Split distribution:")
    print(df["split"].value_counts(dropna=False).to_string())
    summarize_labels(df)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Manifest saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
