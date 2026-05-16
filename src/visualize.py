from __future__ import annotations

import cv2
import numpy as np

from .preprocess import bgr_to_rgb
from .roi_selection import normalize_roi


# OpenCV memakai urutan warna BGR, bukan RGB.
WOUND_COLOR = (0, 255, 0)      # hijau untuk area luka
BLOOD_COLOR = (0, 0, 255)      # merah untuk area darah
CONTOUR_COLOR = (0, 255, 255)  # kuning untuk garis batas luka


def colorize_mask(mask, color):
    overlay = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    overlay[mask > 0] = color
    return overlay


def blend_overlay(image_bgr, mask, color, alpha: float = 0.35):
    """Blend warna hanya pada area mask.

    Versi sebelumnya memakai cv2.addWeighted ke seluruh gambar. Hasilnya
    memang tidak mengubah background secara besar, tetapi area mask bisa
    terlihat terlalu menyala/menutup detail. Fungsi ini hanya mencampur
    warna pada piksel mask sehingga gambar asli tetap lebih jelas.
    """
    output = image_bgr.copy()
    if mask is None or mask.size == 0:
        return output

    alpha = float(np.clip(alpha, 0.0, 1.0))
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return output

    color_layer = np.zeros_like(output, dtype=np.uint8)
    color_layer[:, :] = color
    blended = cv2.addWeighted(output, 1.0 - alpha, color_layer, alpha, 0)
    output[mask_bool] = blended[mask_bool]
    return output


def draw_mask_contour(image_bgr, mask, color=CONTOUR_COLOR, thickness: int = 2):
    output = image_bgr.copy()
    if mask is None or mask.size == 0:
        return output
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(output, contours, -1, color, thickness)
    return output


def overlay_wound_and_blood(roi_bgr, wound_mask, blood_mask, show_contours: bool = True):
    """Buat overlay segmentasi yang lebih rapi.

    - Area luka diberi hijau transparan tipis agar detail luka masih terlihat.
    - Area darah diberi merah transparan lebih kuat.
    - Garis kuning menunjukkan batas area luka.
    """
    result = roi_bgr.copy()
    result = blend_overlay(result, wound_mask, WOUND_COLOR, alpha=0.22)
    result = blend_overlay(result, blood_mask, BLOOD_COLOR, alpha=0.55)

    if show_contours:
        result = draw_mask_contour(result, wound_mask, color=CONTOUR_COLOR, thickness=2)
        result = draw_mask_contour(result, blood_mask, color=(0, 0, 180), thickness=1)

    return result


def place_roi_result_on_image(image_bgr, roi, roi_result_bgr):
    output = image_bgr.copy()
    x, y, w, h = normalize_roi(roi, image_bgr.shape)
    output[y:y + h, x:x + w] = roi_result_bgr
    cv2.rectangle(output, (x, y), (x + w, y + h), CONTOUR_COLOR, 2)
    return output


def add_text_block(
    image_bgr,
    lines: list[str],
    origin=(12, 24),
    font_scale: float = 0.45,
    thickness: int = 1,
    line_height: int = 20,
    with_background: bool = True,
):
    """Tambahkan teks kecil di kiri atas.

    Fungsi ini tetap disediakan jika ingin menyimpan overlay dengan angka
    metrik. Namun secara default pipeline sekarang tidak lagi menulis teks
    besar di atas luka supaya gambar hasil segmentasi mudah dilihat.
    """
    output = image_bgr.copy()
    if not lines:
        return output

    x, y = origin

    if with_background:
        widths = []
        heights = []
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            widths.append(tw)
            heights.append(th)

        box_w = max(widths) + 16
        box_h = line_height * len(lines) + 12
        x1 = max(0, x - 8)
        y1 = max(0, y - max(heights) - 8)
        x2 = min(output.shape[1], x1 + box_w)
        y2 = min(output.shape[0], y1 + box_h)

        panel = output.copy()
        cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 0, 0), -1)
        output = cv2.addWeighted(panel, 0.35, output, 0.65, 0)

    for line in lines:
        cv2.putText(
            output,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (20, 20, 20),
            thickness,
            cv2.LINE_AA,
        )
        y += line_height
    return output


def build_preview_grid(original_bgr, overlay_bgr, wound_mask, blood_mask):
    wound_vis = cv2.cvtColor(wound_mask, cv2.COLOR_GRAY2BGR)
    blood_vis = cv2.cvtColor(blood_mask, cv2.COLOR_GRAY2BGR)

    top = np.hstack([original_bgr, overlay_bgr])
    bottom = np.hstack([wound_vis, blood_vis])

    if top.shape[1] != bottom.shape[1]:
        bottom = cv2.resize(bottom, (top.shape[1], bottom.shape[0]))

    return np.vstack([top, bottom])


def to_rgb(image_bgr):
    return bgr_to_rgb(image_bgr)
