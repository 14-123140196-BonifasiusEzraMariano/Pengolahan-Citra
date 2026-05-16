from __future__ import annotations

import cv2
import numpy as np

from .mask_utils import clean_binary_mask


# Hue merah berada di dua ujung skala HSV OpenCV: 0-an dan 170-an.
# Nilai dibuat agak longgar agar darah yang terkena cahaya/kamera tetap masuk.
DEFAULT_BLOOD_RANGES = [
    ((0, 35, 25), (18, 255, 255)),
    ((165, 35, 25), (180, 255, 255)),
]


def segment_blood_hsv(roi_bgr, wound_mask=None, kernel_size: int = 5, min_area: int = 60):
    """Segmentasi area darah berbasis HSV + dominasi kanal merah.

    Perbaikan utama:
    - Threshold merah dibuat lebih toleran untuk foto kamera nyata.
    - Darah gelap/coklat kemerahan ikut dipertimbangkan.
    - Jika ada wound_mask, darah hanya dihitung di dalam area luka.
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask_hsv = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for lower, upper in DEFAULT_BLOOD_RANGES:
        lower_arr = np.array(lower, dtype=np.uint8)
        upper_arr = np.array(upper, dtype=np.uint8)
        partial = cv2.inRange(hsv, lower_arr, upper_arr)
        mask_hsv = cv2.bitwise_or(mask_hsv, partial)

    b, g, r = cv2.split(roi_bgr)
    r16 = r.astype(np.int16)
    g16 = g.astype(np.int16)
    b16 = b.astype(np.int16)
    red_excess = r16 - np.maximum(g16, b16)

    # Darah segar: merah dominan, tetapi tidak harus sangat gelap.
    fresh_blood = (
        (r16 >= 70)
        & (red_excess >= 25)
        & (r16 > (1.12 * g16 + 8))
        & (r16 > (1.08 * b16 + 8))
    )

    # Darah lebih tua/gelap: saturasi cukup tinggi dan value lebih rendah.
    dark_blood = (
        (((h <= 22) | (h >= 160)) & (s >= 45) & (v >= 20) & (v <= 170))
        & (r16 >= 35)
        & (r16 > (1.03 * g16 + 4))
        & (r16 > (1.01 * b16 + 4))
    )

    mask_logic = np.where(fresh_blood | dark_blood, 255, 0).astype(np.uint8)
    mask = cv2.bitwise_and(mask_hsv, mask_logic)

    if wound_mask is not None:
        # Erosi kecil mencegah darah palsu di tepi ROI ikut terhitung.
        inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner_wound_mask = cv2.erode(wound_mask, inner_kernel, iterations=1)
        if np.count_nonzero(inner_wound_mask) > 0:
            mask = cv2.bitwise_and(mask, inner_wound_mask)
        else:
            mask = cv2.bitwise_and(mask, wound_mask)

    mask = clean_binary_mask(mask, kernel_size=kernel_size, min_area=min_area, keep_largest=False)
    return mask
