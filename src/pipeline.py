from __future__ import annotations

from typing import Optional

from .classifier import classify_by_ratio
from .config import ClassificationConfig, SegmentationConfig
from .measurement import calculate_area_metrics
from .preprocess import apply_clahe_bgr, blur_image, resize_keep_aspect
from .roi_selection import crop_roi
from .segment_blood import segment_blood_hsv
from .segment_wound import segment_wound_with_grabcut
from .visualize import add_text_block, build_preview_grid, overlay_wound_and_blood, place_roi_result_on_image


def analyze_image(
    image_bgr,
    roi: Optional[tuple[int, int, int, int]] = None,
    seg_config: SegmentationConfig | None = None,
    cls_config: ClassificationConfig | None = None,
    draw_text: bool = True,
):
    """Analisis satu citra luka.

    Secara default sekarang draw_text=True agar metrik utama langsung terlihat
    pada overlay: wound percentage, blood percentage, blood ratio, dan label.
    """
    if seg_config is None:
        seg_config = SegmentationConfig()
    if cls_config is None:
        cls_config = ClassificationConfig()

    working_image = resize_keep_aspect(image_bgr, max_size=seg_config.max_display_size)
    roi_image, normalized_roi = crop_roi(working_image, roi)

    preprocessed_roi = apply_clahe_bgr(roi_image)
    preprocessed_roi = blur_image(preprocessed_roi, kernel_size=5)

    wound_mask = segment_wound_with_grabcut(
        preprocessed_roi,
        iterations=seg_config.grabcut_iterations,
        kernel_size=seg_config.wound_kernel_size,
        min_area=seg_config.min_wound_area,
    )

    blood_mask = segment_blood_hsv(
        preprocessed_roi,
        wound_mask=wound_mask,
        kernel_size=seg_config.blood_kernel_size,
        min_area=seg_config.min_blood_area,
    )

    roi_pixels = int(roi_image.shape[0] * roi_image.shape[1])
    metrics = calculate_area_metrics(wound_mask, blood_mask, total_pixels=roi_pixels)
    predicted_label = classify_by_ratio(metrics["blood_ratio"], config=cls_config)

    result_roi = overlay_wound_and_blood(roi_image, wound_mask, blood_mask)
    result_full = place_roi_result_on_image(working_image, normalized_roi, result_roi)

    text_lines = [
        f"Wound px         : {metrics['wound_pixels']}",
        f"Blood px         : {metrics['blood_pixels']}",
        f"Wound percentage : {metrics['wound_percentage']:.2f}%",
        f"Blood percentage : {metrics['blood_percentage']:.2f}%",
        f"Blood ratio      : {metrics['blood_ratio']:.4f}",
        f"Label            : {predicted_label}",
    ]
    if draw_text:
        result_full = add_text_block(result_full, text_lines)

    preview = build_preview_grid(roi_image, result_roi, wound_mask, blood_mask)

    result = {
        "working_image": working_image,
        "roi": normalized_roi,
        "roi_image": roi_image,
        "preprocessed_roi": preprocessed_roi,
        "wound_mask": wound_mask,
        "blood_mask": blood_mask,
        "result_roi": result_roi,
        "result_full": result_full,
        "preview": preview,
        "metrics_text": text_lines,
        "metrics": {
            **metrics,
            "predicted_label": predicted_label,
            "roi_x": normalized_roi[0],
            "roi_y": normalized_roi[1],
            "roi_w": normalized_roi[2],
            "roi_h": normalized_roi[3],
        },
    }
    return result
