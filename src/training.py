from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder


EXCLUDED_COLUMNS = {
    "filename",
    "stem",
    "image_path",
    "predicted_label",
    "pseudo_label_rule_based",
    "severity_label",
}


class NotEnoughDataError(ValueError):
    pass



def prepare_training_frame(df: pd.DataFrame, label_col: str = "severity_label"):
    working = df.copy()
    working[label_col] = working[label_col].fillna("").astype(str).str.strip().str.lower()
    working = working[working[label_col] != ""].reset_index(drop=True)

    if len(working) < 4:
        raise NotEnoughDataError(
            "Data berlabel masih terlalu sedikit. Minimal siapkan 4 gambar berlabel untuk mulai training baseline."
        )

    n_classes = working[label_col].nunique()
    if n_classes < 2:
        raise NotEnoughDataError("Training butuh minimal 2 kelas berbeda pada kolom label.")

    feature_cols = [c for c in working.columns if c not in EXCLUDED_COLUMNS and pd.api.types.is_numeric_dtype(working[c])]
    if not feature_cols:
        raise NotEnoughDataError("Tidak ada kolom fitur numerik yang bisa dipakai untuk training.")

    X = working[feature_cols].astype(float)
    y_text = working[label_col].astype(str)
    le = LabelEncoder()
    y = le.fit_transform(y_text)

    return working, X, y, le, feature_cols



def choose_cv_strategy(y: np.ndarray):
    _, counts = np.unique(y, return_counts=True)
    min_class_count = int(counts.min())

    if min_class_count >= 2:
        n_splits = min(5, min_class_count, len(y))
        if n_splits >= 2:
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    return LeaveOneOut()



def build_baseline_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=1,
        random_state=42,
        class_weight="balanced",
    )



def evaluate_baseline_classifier(df: pd.DataFrame, label_col: str = "severity_label") -> dict[str, Any]:
    working, X, y, le, feature_cols = prepare_training_frame(df, label_col=label_col)
    model = build_baseline_model()
    cv = choose_cv_strategy(y)

    y_pred = cross_val_predict(model, X, y, cv=cv)
    target_names = list(le.classes_)

    result: dict[str, Any] = {
        "num_samples": int(len(X)),
        "classes": target_names,
        "feature_columns": feature_cols,
        "cv_strategy": cv.__class__.__name__,
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "classification_report": classification_report(
            y,
            y_pred,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
    }
    return result



def train_and_save_baseline_classifier(df: pd.DataFrame, output_path: str | Path,
                                       label_col: str = "severity_label") -> Path:
    _, X, y, le, feature_cols = prepare_training_frame(df, label_col=label_col)
    model = build_baseline_model()
    model.fit(X, y)

    package = {
        "model": model,
        "label_encoder": le,
        "feature_columns": feature_cols,
        "label_col": label_col,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(package, f)
    return output_path



def load_model_package(model_path: str | Path) -> dict[str, Any]:
    model_path = Path(model_path)
    with model_path.open("rb") as f:
        return pickle.load(f)



def predict_from_dataframe(df: pd.DataFrame, model_package: dict[str, Any]) -> pd.DataFrame:
    feature_cols = model_package["feature_columns"]
    X = df[feature_cols].astype(float)
    y_pred = model_package["model"].predict(X)
    labels = model_package["label_encoder"].inverse_transform(y_pred)

    output = df.copy()
    output["model_prediction"] = labels
    return output
