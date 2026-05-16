from __future__ import annotations

import cv2
import numpy as np

from .mask_utils import clean_binary_mask


def _color_wound_candidate(roi_bgr):
    """Kandidat warna luka untuk membatasi hasil GrabCut.

    Baseline ini difokuskan untuk luka berdarah/terbuka: merah, coklat,
    jaringan gelap, dan sebagian kuning/slough. Tujuannya bukan mengganti
    training, tetapi mencegah mask hijau melebar ke kulit/background.
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    red_brown = (((h <= 35) | (h >= 165)) & (s >= 22) & (v >= 20))
    yellow_tissue = ((h >= 12) & (h <= 45) & (s >= 35) & (v >= 45) & (v <= 245))
    dark_tissue = ((v <= 95) & (s >= 18))

    candidate = red_brown | yellow_tissue | dark_tissue
    return np.where(candidate, 255, 0).astype(np.uint8)


def _fallback_wound_mask(roi_bgr, kernel_size: int, min_area: int):
    candidate = _color_wound_candidate(roi_bgr)
    return clean_binary_mask(candidate, kernel_size=kernel_size, min_area=min_area, keep_largest=True)


def segment_wound_with_grabcut(roi_bgr, iterations: int = 5, kernel_size: int = 7, min_area: int = 300):
    """Segmentasi area luka berbasis GrabCut + penyaring warna luka.

    Asumsi:
    - ROI yang diberikan sudah fokus pada area luka.
    - Jika ROI belum dipilih manual, penyaring warna membantu agar hasil
      GrabCut tidak menutupi terlalu banyak kulit/background.
    """
    h, w = roi_bgr.shape[:2]
    if h < 10 or w < 10:
        return np.zeros((h, w), dtype=np.uint8)

    margin_x = max(1, int(0.05 * w))
    margin_y = max(1, int(0.05 * h))
    rect_w = max(1, w - 2 * margin_x)
    rect_h = max(1, h - 2 * margin_y)
    rect = (margin_x, margin_y, rect_w, rect_h)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(roi_bgr, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return _fallback_wound_mask(roi_bgr, kernel_size=kernel_size, min_area=min_area)

    grabcut_binary = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    grabcut_binary = clean_binary_mask(
        grabcut_binary,
        kernel_size=kernel_size,
        min_area=min_area,
        keep_largest=True,
    )

    # Batasi GrabCut dengan kandidat warna luka agar mask tidak melebar.
    color_candidate = _color_wound_candidate(roi_bgr)
    refined = cv2.bitwise_and(grabcut_binary, color_candidate)
    refined = clean_binary_mask(refined, kernel_size=kernel_size, min_area=min_area, keep_largest=True)

    # Jika penyaring warna terlalu agresif dan mask menjadi kosong, pakai hasil GrabCut.
    if np.count_nonzero(refined) >= min_area:
        return refined

    fallback = _fallback_wound_mask(roi_bgr, kernel_size=kernel_size, min_area=min_area)
    if np.count_nonzero(fallback) >= min_area:
        return fallback

    return grabcut_binary
