from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import cv2


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS])


def load_image(image_path: str | Path):
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {image_path}")
    return image


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_image(path: str | Path, image_bgr) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    cv2.imwrite(str(path), image_bgr)
    return path


def save_json(path: str | Path, data: dict) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def save_metrics_csv(path: str | Path, rows: Iterable[dict]) -> Path:
    rows = list(rows)
    path = Path(path)
    ensure_dir(path.parent)

    if not rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write("")
        return path

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
