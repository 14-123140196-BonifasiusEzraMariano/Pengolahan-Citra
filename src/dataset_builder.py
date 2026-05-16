from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .features import extract_handcrafted_features
from .io_utils import ensure_dir, list_images, load_image, save_image
from .pipeline import analyze_image


def _load_labels_map(labels_csv: str | Path | None) -> dict[str, str]:
    if labels_csv is None:
        return {}

    labels_path = Path(labels_csv)
    if not labels_path.exists():
        return {}

    df = pd.read_csv(labels_path)
    if "filename" not in df.columns:
        raise ValueError("File label harus memiliki kolom 'filename'.")

    label_column = None
    for candidate in ("severity_label", "label", "class_label"):
        if candidate in df.columns:
            label_column = candidate
            break

    if label_column is None:
        return {}

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        filename = str(row["filename"]).strip()
        label = "" if pd.isna(row[label_column]) else str(row[label_column]).strip()
        mapping[filename] = label
    return mapping


def _save_artifacts(sample_dir: Path, stem: str, result: dict):
    save_image(sample_dir / f"{stem}_overlay.png", result["result_full"])
    save_image(sample_dir / f"{stem}_preview.png", result["preview"])
    save_image(sample_dir / f"{stem}_wound_mask.png", result["wound_mask"])
    save_image(sample_dir / f"{stem}_blood_mask.png", result["blood_mask"])


def build_feature_row(image_path: str | Path, labels_map: dict[str, str] | None = None,
                      save_artifacts: bool = False, output_dir: str | Path | None = None) -> dict:
    image_path = Path(image_path)
    image_bgr = load_image(image_path)
    result = analyze_image(image_bgr)

    if save_artifacts and output_dir is not None:
        sample_dir = ensure_dir(Path(output_dir) / image_path.stem)
        _save_artifacts(sample_dir, image_path.stem, result)

    handcrafted = extract_handcrafted_features(
        roi_bgr=result["roi_image"],
        wound_mask=result["wound_mask"],
        blood_mask=result["blood_mask"],
    )

    severity_label = ""
    if labels_map is not None:
        severity_label = labels_map.get(image_path.name, labels_map.get(image_path.stem, ""))

    return {
        "filename": image_path.name,
        "stem": image_path.stem,
        "image_path": str(image_path),
        **result["metrics"],
        **handcrafted,
        "pseudo_label_rule_based": result["metrics"]["predicted_label"],
        "severity_label": severity_label,
    }


def build_dataset_from_folder(input_dir: str | Path, output_dir: str | Path,
                              labels_csv: str | Path | None = None,
                              save_artifacts: bool = True) -> pd.DataFrame:
    input_dir = Path(input_dir)
    output_dir = ensure_dir(output_dir)
    labels_map = _load_labels_map(labels_csv)

    image_paths = list_images(input_dir)
    rows: list[dict] = []
    for image_path in image_paths:
        row = build_feature_row(
            image_path=image_path,
            labels_map=labels_map,
            save_artifacts=save_artifacts,
            output_dir=output_dir,
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    dataset_csv = output_dir / "dataset_features.csv"
    df.to_csv(dataset_csv, index=False)
    return df


def summarize_dataset(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "num_images": 0,
            "num_labeled": 0,
            "available_classes": [],
        }

    labeled = df[df["severity_label"].astype(str).str.strip() != ""]
    classes = sorted([c for c in labeled["severity_label"].astype(str).unique() if c])
    return {
        "num_images": int(len(df)),
        "num_labeled": int(len(labeled)),
        "available_classes": classes,
    }
