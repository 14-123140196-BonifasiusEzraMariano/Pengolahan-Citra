from __future__ import annotations

from .config import ClassificationConfig


def classify_by_ratio(blood_ratio: float, config: ClassificationConfig | None = None) -> str:
    if config is None:
        config = ClassificationConfig()

    if blood_ratio < config.ringan_threshold:
        return "ringan"
    if blood_ratio < config.sedang_threshold:
        return "sedang"
    return "berat"
