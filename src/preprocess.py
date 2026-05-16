from __future__ import annotations

import cv2
import numpy as np


def resize_keep_aspect(image_bgr, max_size: int = 900):
    h, w = image_bgr.shape[:2]
    longest_side = max(h, w)
    if longest_side <= max_size:
        return image_bgr.copy()

    scale = max_size / float(longest_side)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def apply_clahe_bgr(image_bgr, clip_limit: float = 2.0, grid_size: int = 8):
    """Meningkatkan kontras lokal dengan CLAHE di channel L (Lab)."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def blur_image(image_bgr, kernel_size: int = 5):
    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image_bgr, (kernel_size, kernel_size), 0)
