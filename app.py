from __future__ import annotations

import argparse
from pathlib import Path


from src.io_utils import load_image, save_image, save_json, save_metrics_csv, ensure_dir
from src.pipeline import analyze_image
from src.roi_selection import select_roi_cv2
from src.visualize import to_rgb


def parse_args():
    parser = argparse.ArgumentParser(description="Prototype analisis luka berdarah tanpa training.")
    parser.add_argument("--image", type=str, default="data/raw/luka001.jpg", help="Path gambar input.")
    parser.add_argument("--output-dir", type=str, default="data/results", help="Folder penyimpanan hasil.")
    parser.add_argument("--select-roi", action="store_true", help="Pilih ROI manual memakai jendela OpenCV.")
    parser.add_argument("--show", action="store_true", help="Tampilkan hasil dengan matplotlib.")
    parser.add_argument(
        "--draw-text",
        action="store_true",
        help="Paksa tampilkan blok metrik pada overlay. Notebook sekarang default menampilkan teks ini.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)
    output_dir = ensure_dir(args.output_dir)

    image_bgr = load_image(image_path)
    roi = select_roi_cv2(image_bgr) if args.select_roi else None

    result = analyze_image(image_bgr, roi=roi, draw_text=args.draw_text)
    stem = image_path.stem

    preview_path = save_image(output_dir / f"{stem}_preview.png", result["preview"])
    overlay_path = save_image(output_dir / f"{stem}_overlay.png", result["result_full"])
    wound_mask_path = save_image(output_dir / f"{stem}_wound_mask.png", result["wound_mask"])
    blood_mask_path = save_image(output_dir / f"{stem}_blood_mask.png", result["blood_mask"])
    json_path = save_json(output_dir / f"{stem}_metrics.json", result["metrics"])
    csv_path = save_metrics_csv(output_dir / f"{stem}_metrics.csv", [result["metrics"]])

    print("=== HASIL ANALISIS ===")
    for key, value in result["metrics"].items():
        print(f"{key}: {value}")
    print("\nFile hasil tersimpan:")
    print(f"- Preview    : {preview_path}")
    print(f"- Overlay    : {overlay_path}")
    print(f"- Wound mask : {wound_mask_path}")
    print(f"- Blood mask : {blood_mask_path}")
    print(f"- JSON       : {json_path}")
    print(f"- CSV        : {csv_path}")

    if args.show:
        import matplotlib.pyplot as plt

        m = result['metrics']
        plt.figure(figsize=(12, 8))
        plt.imshow(to_rgb(result["result_full"]))
        plt.title(
            f"Overlay hasil segmentasi | Wound: {m['wound_percentage']:.2f}% | "
            f"Blood: {m['blood_percentage']:.2f}% | Ratio: {m['blood_ratio']:.4f}"
        )
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
