from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .measurement import count_white_pixels


def _safe_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    values = values.astype(np.float32)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _largest_contour(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def extract_handcrafted_features(roi_bgr: np.ndarray, wound_mask: np.ndarray, blood_mask: np.ndarray) -> dict[str, Any]:
    """Ekstrak fitur klasik dari ROI, mask luka, dan mask darah.

    Fitur ini dipakai sebagai baseline awal untuk training classifier ringan
    ketika data masih sedikit. Untuk model segmentasi deep learning, fitur ini
    tidak cukup; nantinya Anda tetap membutuhkan mask anotasi manual.
    """
    wound_pixels = count_white_pixels(wound_mask)
    blood_pixels = count_white_pixels(blood_mask)
    wound_ratio = blood_pixels / float(wound_pixels) if wound_pixels > 0 else 0.0

    largest = _largest_contour(wound_mask)
    if largest is None:
        bbox_x = bbox_y = bbox_w = bbox_h = 0
        perimeter = 0.0
        bbox_area = 0
        fill_ratio = 0.0
        compactness = 0.0
    else:
        bbox_x, bbox_y, bbox_w, bbox_h = cv2.boundingRect(largest)
        perimeter = float(cv2.arcLength(largest, True))
        bbox_area = int(bbox_w * bbox_h)
        fill_ratio = float(wound_pixels / bbox_area) if bbox_area > 0 else 0.0
        compactness = float((4.0 * np.pi * wound_pixels) / (perimeter ** 2)) if perimeter > 0 else 0.0

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(roi_bgr)
    h, s, v = cv2.split(hsv)
    red_excess = r.astype(np.int16) - np.maximum(g, b).astype(np.int16)

    wound_region = wound_mask > 0
    blood_region = blood_mask > 0

    b_stats = _safe_stats(b[wound_region])
    g_stats = _safe_stats(g[wound_region])
    r_stats = _safe_stats(r[wound_region])
    h_stats = _safe_stats(h[wound_region])
    s_stats = _safe_stats(s[wound_region])
    v_stats = _safe_stats(v[wound_region])
    red_excess_wound = _safe_stats(red_excess[wound_region])
    red_excess_blood = _safe_stats(red_excess[blood_region])

    return {
        "wound_bbox_x": int(bbox_x),
        "wound_bbox_y": int(bbox_y),
        "wound_bbox_w": int(bbox_w),
        "wound_bbox_h": int(bbox_h),
        "wound_bbox_area": int(bbox_area),
        "wound_perimeter": round(perimeter, 4),
        "wound_fill_ratio": round(fill_ratio, 6),
        "wound_compactness": round(compactness, 6),
        "mean_b_wound": round(b_stats["mean"], 4),
        "std_b_wound": round(b_stats["std"], 4),
        "mean_g_wound": round(g_stats["mean"], 4),
        "std_g_wound": round(g_stats["std"], 4),
        "mean_r_wound": round(r_stats["mean"], 4),
        "std_r_wound": round(r_stats["std"], 4),
        "mean_h_wound": round(h_stats["mean"], 4),
        "std_h_wound": round(h_stats["std"], 4),
        "mean_s_wound": round(s_stats["mean"], 4),
        "std_s_wound": round(s_stats["std"], 4),
        "mean_v_wound": round(v_stats["mean"], 4),
        "std_v_wound": round(v_stats["std"], 4),
        "mean_red_excess_wound": round(red_excess_wound["mean"], 4),
        "std_red_excess_wound": round(red_excess_wound["std"], 4),
        "max_red_excess_wound": round(red_excess_wound["max"], 4),
        "mean_red_excess_blood": round(red_excess_blood["mean"], 4),
        "std_red_excess_blood": round(red_excess_blood["std"], 4),
        "max_red_excess_blood": round(red_excess_blood["max"], 4),
        "blood_to_wound_ratio_feature": round(wound_ratio, 6),
    }
