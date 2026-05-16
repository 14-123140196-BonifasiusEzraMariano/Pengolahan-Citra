from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset_builder import build_dataset_from_folder, summarize_dataset



def parse_args():
    parser = argparse.ArgumentParser(description="Analisis batch gambar luka dan bangun dataset fitur awal.")
    parser.add_argument("--input-dir", type=str, default="data/raw", help="Folder gambar input.")
    parser.add_argument("--output-dir", type=str, default="data/batch_results", help="Folder hasil batch.")
    parser.add_argument("--labels-csv", type=str, default="data/labels/labels_template.csv", help="CSV label manual.")
    parser.add_argument(
        "--no-save-artifacts",
        action="store_true",
        help="Jika aktif, overlay/mask per gambar tidak disimpan.",
    )
    return parser.parse_args()



def main():
    args = parse_args()
    df = build_dataset_from_folder(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        labels_csv=Path(args.labels_csv) if args.labels_csv else None,
        save_artifacts=not args.no_save_artifacts,
    )

    summary = summarize_dataset(df)
    print("=== RINGKASAN DATASET ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    if df.empty:
        print("\nTidak ada gambar yang ditemukan.")
        return

    display_cols = [
        c for c in ["filename", "blood_ratio", "pseudo_label_rule_based", "severity_label"] if c in df.columns
    ]
    print("\n=== CONTOH DATA ===")
    print(df[display_cols].to_string(index=False))
    print(f"\nDataset fitur tersimpan di: {Path(args.output_dir) / 'dataset_features.csv'}")


if __name__ == "__main__":
    main()
