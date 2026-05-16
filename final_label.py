import pandas as pd


INPUT_PATH = "data/batch_results/manual_mask_features.csv"
OUTPUT_PATH = "data/batch_results/manual_mask_features_labeled.csv"


def classify_by_ratio(ratio):
    if ratio < 0.25:
        return "ringan"
    elif ratio <= 0.45:
        return "sedang"
    else:
        return "berat"


df = pd.read_csv(INPUT_PATH)

df["final_label"] = df["blood_ratio"].apply(classify_by_ratio)

df.to_csv(OUTPUT_PATH, index=False)

print(f"[OK] File berhasil dibuat: {OUTPUT_PATH}")
print(df)