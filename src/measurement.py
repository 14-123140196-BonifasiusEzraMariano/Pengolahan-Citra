from __future__ import annotations

import numpy as np


def count_white_pixels(mask) -> int:
    return int(np.count_nonzero(mask > 0))


def calculate_area_metrics(wound_mask, blood_mask, total_pixels: int | None = None):
    """Hitung metrik area luka dan darah.

    Definisi metrik:
    - wound_percentage = wound_pixels / total_pixels * 100
    - blood_percentage = blood_pixels / total_pixels * 100
    - blood_ratio = blood_pixels / wound_pixels

    total_pixels default-nya adalah jumlah piksel ROI.
    """
    wound_pixels = count_white_pixels(wound_mask)
    blood_pixels = count_white_pixels(blood_mask)

    if total_pixels is None:
        total_pixels = int(wound_mask.shape[0] * wound_mask.shape[1])
    else:
        total_pixels = int(total_pixels)

    if total_pixels <= 0:
        wound_percentage = 0.0
        blood_percentage = 0.0
    else:
        wound_percentage = wound_pixels / float(total_pixels)
        blood_percentage = blood_pixels / float(total_pixels)

    if wound_pixels == 0:
        blood_ratio = 0.0
    else:
        blood_ratio = blood_pixels / float(wound_pixels)

    return {
        "roi_pixels": total_pixels,
        "wound_pixels": wound_pixels,
        "blood_pixels": blood_pixels,
        "wound_percentage": round(wound_percentage * 100.0, 3),
        "blood_percentage": round(blood_percentage * 100.0, 3),
        "blood_ratio": round(blood_ratio, 6),
    }
