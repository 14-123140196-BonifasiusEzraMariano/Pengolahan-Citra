from dataclasses import dataclass


@dataclass
class SegmentationConfig:
    """Konfigurasi segmentasi dan pembersihan mask."""

    max_display_size: int = 900
    grabcut_iterations: int = 5
    wound_kernel_size: int = 7
    blood_kernel_size: int = 5
    min_wound_area: int = 300
    min_blood_area: int = 60


@dataclass
class ClassificationConfig:
    """Ambang klasifikasi awal berbasis rasio darah/luka.

    Nilai ini MASIH SEMENTARA dan harus disesuaikan lagi
    setelah Anda memiliki data luka asli.
    """

    ringan_threshold: float = 0.10
    sedang_threshold: float = 0.30
