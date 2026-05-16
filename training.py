from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


DATA_PATH = Path("data/batch_results/manual_mask_features_labeled.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "wound_severity_classifier.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Hapus data yang labelnya kosong
df = df.dropna(subset=["final_label"])

# Fitur yang dipakai untuk klasifikasi
feature_columns = [
    "wound_area",
    "blood_area",
    "blood_ratio"
]

X = df[feature_columns]
y = df["final_label"]

print("Jumlah data:", len(df))
print("\nDistribusi label:")
print(y.value_counts())

if y.nunique() < 2:
    raise ValueError("Training butuh minimal 2 kelas. Tambahkan data ringan/sedang/berat.")

# Kalau data masih sedikit, evaluasi belum terlalu kuat
can_stratify = y.value_counts().min() >= 2

if can_stratify and len(df) >= 10:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== HASIL EVALUASI ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

else:
    print("\n[INFO] Data masih sedikit atau ada kelas yang jumlahnya kurang dari 2.")
    print("[INFO] Model akan dilatih dengan semua data tanpa evaluasi train-test.")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X, y)

# Simpan model dan daftar fitur
joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns
    },
    MODEL_PATH
)

print(f"\n[OK] Model berhasil disimpan ke: {MODEL_PATH}")