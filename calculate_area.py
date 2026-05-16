from pathlib import Path

import cv2
import numpy as np
import pandas as pd


IMAGE_DIR = Path("data/segmentation/images")
WOUND_MASK_DIR = Path("data/segmentation/masks_wound")
BLOOD_MASK_DIR = Path("data/segmentation/masks_blood")

OUTPUT_PATH = Path("data/batch_results/manual_mask_features.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

rows = []

for wound_mask_path in WOUND_MASK_DIR.glob("*.png"):
    filename_stem = wound_mask_path.stem

    blood_mask_path = BLOOD_MASK_DIR / f"{filename_stem}.png"

    image_path = None
    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = IMAGE_DIR / f"{filename_stem}{ext}"
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        print(f"[SKIP] Gambar tidak ditemukan untuk: {filename_stem}")
        continue

    if not blood_mask_path.exists():
        print(f"[SKIP] Mask blood tidak ditemukan untuk: {filename_stem}")
        continue

    wound_mask = cv2.imread(str(wound_mask_path), cv2.IMREAD_GRAYSCALE)
    blood_mask = cv2.imread(str(blood_mask_path), cv2.IMREAD_GRAYSCALE)

    if wound_mask is None:
        print(f"[SKIP] Gagal membaca mask wound: {wound_mask_path}")
        continue

    if blood_mask is None:
        print(f"[SKIP] Gagal membaca mask blood: {blood_mask_path}")
        continue

    wound_area = int(np.count_nonzero(wound_mask > 0))
    blood_area = int(np.count_nonzero(blood_mask > 0))

    if wound_area > 0:
        blood_ratio = blood_area / wound_area
    else:
        blood_ratio = 0

    rows.append({
        "filename": image_path.name,
        "wound_area": wound_area,
        "blood_area": blood_area,
        "blood_ratio": blood_ratio
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_PATH, index=False)

print(f"[OK] File berhasil dibuat: {OUTPUT_PATH}")
print(df)