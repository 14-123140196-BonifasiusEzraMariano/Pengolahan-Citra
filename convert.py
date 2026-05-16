import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_DIR = Path("data/segmentation/images")
ANNOTATION_DIR = Path("data/segmentation/annotations_json")
WOUND_MASK_DIR = Path("data/segmentation/masks_wound")
BLOOD_MASK_DIR = Path("data/segmentation/masks_blood")

WOUND_MASK_DIR.mkdir(parents=True, exist_ok=True)
BLOOD_MASK_DIR.mkdir(parents=True, exist_ok=True)


for json_path in ANNOTATION_DIR.glob("*.json"):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    image_filename = data.get("imagePath", json_path.with_suffix(".jpg").name)
    image_path = IMAGE_DIR / Path(image_filename).name

    if not image_path.exists():
        print(f"[SKIP] Gambar tidak ditemukan: {image_path}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"[SKIP] Gagal membaca gambar: {image_path}")
        continue

    height, width = image.shape[:2]

    wound_mask = np.zeros((height, width), dtype=np.uint8)
    blood_mask = np.zeros((height, width), dtype=np.uint8)

    for shape in data.get("shapes", []):
        label = shape.get("label", "").lower().strip()
        points = np.array(shape.get("points", []), dtype=np.int32)

        if len(points) < 3:
            continue

        if label == "wound":
            cv2.fillPoly(wound_mask, [points], 255)

        elif label == "blood":
            cv2.fillPoly(blood_mask, [points], 255)

        else:
            print(f"[WARNING] Label tidak dikenali: {label}")

    output_name = json_path.stem + ".png"

    cv2.imwrite(str(WOUND_MASK_DIR / output_name), wound_mask)
    cv2.imwrite(str(BLOOD_MASK_DIR / output_name), blood_mask)

    print(f"[OK] {json_path.name} -> {output_name}")