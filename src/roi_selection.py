from __future__ import annotations

from typing import Optional, Tuple

import cv2


ROI = Tuple[int, int, int, int]


def normalize_roi(roi: ROI, image_shape) -> ROI:
    x, y, w, h = roi
    img_h, img_w = image_shape[:2]

    x = max(0, min(int(x), img_w - 1))
    y = max(0, min(int(y), img_h - 1))
    w = max(1, min(int(w), img_w - x))
    h = max(1, min(int(h), img_h - y))
    return x, y, w, h


def select_roi_cv2(image_bgr, window_name: str = "Pilih ROI Luka") -> ROI:
    roi = cv2.selectROI(window_name, image_bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)
    if roi == (0, 0, 0, 0):
        h, w = image_bgr.shape[:2]
        return 0, 0, w, h
    return normalize_roi(roi, image_bgr.shape)


def crop_roi(image_bgr, roi: Optional[ROI]):
    if roi is None:
        h, w = image_bgr.shape[:2]
        roi = (0, 0, w, h)
    x, y, w, h = normalize_roi(roi, image_bgr.shape)
    return image_bgr[y:y + h, x:x + w].copy(), (x, y, w, h)


def draw_roi_rectangle(image_bgr, roi: ROI, color=(0, 255, 255), thickness: int = 2):
    output = image_bgr.copy()
    x, y, w, h = normalize_roi(roi, image_bgr.shape)
    cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
    return output
