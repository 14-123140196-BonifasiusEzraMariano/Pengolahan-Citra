from __future__ import annotations

import argparse
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from src.dataset_builder import build_feature_row
from src.io_utils import ensure_dir, save_json
from src.training import load_model_package, predict_from_dataframe


APP_ROOT = Path(__file__).resolve().parent
DEFAULT_UPLOAD_DIR = APP_ROOT / "data" / "esp32_uploads"
DEFAULT_MODEL_CANDIDATES = [
    APP_ROOT / "models" / "baseline_wound_severity.pkl",
    APP_ROOT / "models" / "baseline_model.pkl",
]


def create_app(model_path: str | Path | None = None, upload_dir: str | Path | None = None) -> Flask:
    app = Flask(__name__)

    app.config["UPLOAD_DIR"] = ensure_dir(upload_dir or DEFAULT_UPLOAD_DIR)
    app.config["RAW_DIR"] = ensure_dir(app.config["UPLOAD_DIR"] / "raw")
    app.config["JSON_DIR"] = ensure_dir(app.config["UPLOAD_DIR"] / "responses")
    app.config["RESULT_DIR"] = ensure_dir(app.config["UPLOAD_DIR"] / "artifacts")
    app.config["MODEL_PATH"] = _resolve_model_path(model_path)
    app.config["MODEL_PACKAGE"] = _safe_load_model(app.config["MODEL_PATH"])

    @app.route("/")
    def home():
        model_path = app.config["MODEL_PATH"]
        return jsonify(
            {
                "status": "ok",
                "message": "Server ESP32 aktif",
                "model_loaded": app.config["MODEL_PACKAGE"] is not None,
                "model_path": str(model_path) if model_path else None,
                "upload_endpoint": "/upload",
            }
        )

    @app.route("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": app.config["MODEL_PACKAGE"] is not None,
                "upload_dir": str(app.config["UPLOAD_DIR"]),
            }
        )

    @app.route("/upload", methods=["POST"])
    def upload():
        raw_bytes = request.get_data()
        if not raw_bytes:
            return jsonify({"status": "error", "message": "Tidak ada data gambar diterima"}), 400

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = app.config["RAW_DIR"] / f"esp32_{stamp}.jpg"
        image_path.write_bytes(raw_bytes)

        try:
            row = build_feature_row(
                image_path=image_path,
                labels_map=None,
                save_artifacts=True,
                output_dir=app.config["RESULT_DIR"],
            )
            prediction_info = _predict_label(row, app.config["MODEL_PACKAGE"])
        except Exception as exc:
            return jsonify(
                {
                    "status": "error",
                    "message": f"Gagal memproses gambar: {exc}",
                    "saved_file": str(image_path),
                }
            ), 500

        response_payload: dict[str, Any] = {
            "status": "ok",
            "saved_file": str(image_path),
            "label": prediction_info["label"],
            "prediction_source": prediction_info["source"],
            "metrics": {
                "wound_pixels": int(row.get("wound_pixels", 0)),
                "blood_pixels": int(row.get("blood_pixels", 0)),
                "blood_ratio": float(row.get("blood_ratio", 0.0)),
                "blood_percentage": float(row.get("blood_percentage", 0.0)),
            },
        }

        save_json(app.config["JSON_DIR"] / f"esp32_{stamp}.json", response_payload)
        return jsonify(response_payload)

    return app


def _resolve_model_path(model_path: str | Path | None) -> Path | None:
    if model_path:
        candidate = Path(model_path)
        if not candidate.is_absolute():
            candidate = APP_ROOT / candidate
        return candidate

    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate

    pkl_files = sorted((APP_ROOT / "models").glob("*.pkl")) if (APP_ROOT / "models").exists() else []
    return pkl_files[0] if pkl_files else None


def _safe_load_model(model_path: Path | None):
    if model_path is None or not model_path.exists():
        return None
    return load_model_package(model_path)


def _predict_label(row: dict[str, Any], model_package: dict[str, Any] | None) -> dict[str, str]:
    if model_package is None:
        return {
            "label": str(row.get("pseudo_label_rule_based", "tidak diketahui")),
            "source": "rule_based_fallback",
        }

    df = pd.DataFrame([row])
    prediction_df = predict_from_dataframe(df, model_package)
    return {
        "label": str(prediction_df.loc[0, "model_prediction"]),
        "source": "trained_model",
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Server penerima gambar ESP32 untuk analisis luka.")
    parser.add_argument("--host", default="0.0.0.0", help="Host Flask.")
    parser.add_argument("--port", default=5000, type=int, help="Port Flask.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path file model .pkl. Jika tidak diisi, server akan mencoba mencari otomatis di folder models/.",
    )
    parser.add_argument(
        "--upload-dir",
        default=str(DEFAULT_UPLOAD_DIR),
        help="Folder penyimpanan gambar upload dan hasil analisis.",
    )
    parser.add_argument("--debug", action="store_true", help="Jalankan Flask dalam mode debug.")
    return parser.parse_args()


def main():
    args = parse_args()
    app = create_app(model_path=args.model_path, upload_dir=args.upload_dir)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
