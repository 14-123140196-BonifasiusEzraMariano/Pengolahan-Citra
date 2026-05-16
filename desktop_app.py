import os
import time
import threading
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox


MODEL_PATH = Path("models/wound_severity_classifier.pkl")
ESP32_UPLOAD_DIR = Path("data/esp32_uploads")
RESULT_DIR = Path("data/results")

ESP32_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


class WoundDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Klasifikasi dan Segmentasi Luka Berdarah")
        self.root.geometry("1100x700")

        self.model_bundle = None
        self.current_image_path = None
        self.last_esp32_file = None
        self.monitoring = False

        self.load_model()
        self.build_ui()

    def load_model(self):
        if MODEL_PATH.exists():
            self.model_bundle = joblib.load(MODEL_PATH)
            print("[OK] Model klasifikasi berhasil dimuat.")
        else:
            print("[WARNING] Model belum ditemukan.")
            self.model_bundle = None

    def build_ui(self):
        title = tk.Label(
            self.root,
            text="Klasifikasi dan Segmentasi Tingkat Luka Berdarah",
            font=("Arial", 18, "bold")
        )
        title.pack(pady=10)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)

        btn_upload = tk.Button(
            button_frame,
            text="Upload Gambar",
            font=("Arial", 12),
            command=self.upload_image,
            width=20
        )
        btn_upload.grid(row=0, column=0, padx=10)

        btn_monitor = tk.Button(
            button_frame,
            text="Monitor ESP32 Upload",
            font=("Arial", 12),
            command=self.start_monitoring_esp32,
            width=20
        )
        btn_monitor.grid(row=0, column=1, padx=10)

        btn_stop = tk.Button(
            button_frame,
            text="Stop Monitor",
            font=("Arial", 12),
            command=self.stop_monitoring_esp32,
            width=20
        )
        btn_stop.grid(row=0, column=2, padx=10)

        image_frame = tk.Frame(self.root)
        image_frame.pack(pady=10)

        self.original_label = tk.Label(image_frame, text="Gambar Asli", font=("Arial", 12, "bold"))
        self.original_label.grid(row=0, column=0)

        self.result_label = tk.Label(image_frame, text="Hasil Segmentasi", font=("Arial", 12, "bold"))
        self.result_label.grid(row=0, column=1)

        self.original_canvas = tk.Label(image_frame, bg="gray", width=420, height=300)
        self.original_canvas.grid(row=1, column=0, padx=10)

        self.result_canvas = tk.Label(image_frame, bg="gray", width=420, height=300)
        self.result_canvas.grid(row=1, column=1, padx=10)

        info_frame = tk.Frame(self.root)
        info_frame.pack(pady=10)

        self.info_text = tk.Text(info_frame, width=100, height=10, font=("Consolas", 11))
        self.info_text.pack()

        self.set_info("Silakan upload gambar atau aktifkan monitor ESP32.")

    def set_info(self, text):
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert(tk.END, text)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Pilih Gambar Luka",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png"),
                ("All Files", "*.*")
            ]
        )

        if file_path:
            self.current_image_path = file_path
            self.process_image(file_path)

    def start_monitoring_esp32(self):
        if self.monitoring:
            messagebox.showinfo("Info", "Monitor ESP32 sudah berjalan.")
            return

        self.monitoring = True
        thread = threading.Thread(target=self.monitor_esp32_folder, daemon=True)
        thread.start()

        self.set_info("Monitor ESP32 aktif. Jika gambar baru masuk ke data/esp32_uploads, sistem akan memproses otomatis.")

    def stop_monitoring_esp32(self):
        self.monitoring = False
        self.set_info("Monitor ESP32 dihentikan.")

    def monitor_esp32_folder(self):
        while self.monitoring:
            image_files = list(ESP32_UPLOAD_DIR.glob("*.jpg")) + list(ESP32_UPLOAD_DIR.glob("*.png")) + list(ESP32_UPLOAD_DIR.glob("*.jpeg"))

            if image_files:
                latest_file = max(image_files, key=os.path.getmtime)

                if latest_file != self.last_esp32_file:
                    self.last_esp32_file = latest_file
                    self.root.after(0, lambda path=str(latest_file): self.process_image(path))

            time.sleep(2)

    def process_image(self, image_path):
        image = cv2.imread(str(image_path))

        if image is None:
            messagebox.showerror("Error", f"Gagal membaca gambar:\n{image_path}")
            return

        wound_mask = self.segment_wound(image)
        blood_mask = self.segment_blood(image)

        wound_area = int(np.count_nonzero(wound_mask > 0))
        blood_area = int(np.count_nonzero(blood_mask > 0))

        if wound_area > 0:
            blood_ratio = blood_area / wound_area
        else:
            blood_ratio = 0

        final_label = self.classify(wound_area, blood_area, blood_ratio)

        overlay = self.create_overlay(image, wound_mask, blood_mask)

        result_path = RESULT_DIR / f"result_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(result_path), overlay)

        self.show_image(image, self.original_canvas)
        self.show_image(overlay, self.result_canvas)

        info = f"""
File gambar  : {image_path}

Wound Area   : {wound_area} px
Blood Area   : {blood_area} px
Blood Ratio  : {blood_ratio:.4f}
Blood Ratio  : {blood_ratio * 100:.2f} %

Hasil Kelas  : {final_label}

Keterangan:
- Area hijau  = area luka / wound
- Area merah  = area darah / blood

Hasil overlay disimpan di:
{result_path}
"""
        self.set_info(info)

    def segment_wound(self, image_bgr):
        """
        Segmentasi luka versi awal.
        Untuk sementara memakai pendekatan HSV.
        Nanti bisa diganti dengan model segmentasi AI.
        """
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        lower_red1 = np.array([0, 30, 30])
        upper_red1 = np.array([15, 255, 255])

        lower_red2 = np.array([160, 30, 30])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        mask = cv2.bitwise_or(mask1, mask2)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def segment_blood(self, image_bgr):
        """
        Segmentasi darah versi awal.
        Darah biasanya lebih merah pekat/gelap.
        Threshold ini perlu Anda sesuaikan dengan dataset sendiri.
        """
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        lower_blood1 = np.array([0, 80, 20])
        upper_blood1 = np.array([12, 255, 180])

        lower_blood2 = np.array([165, 80, 20])
        upper_blood2 = np.array([180, 255, 180])

        mask1 = cv2.inRange(hsv, lower_blood1, upper_blood1)
        mask2 = cv2.inRange(hsv, lower_blood2, upper_blood2)

        mask = cv2.bitwise_or(mask1, mask2)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def classify(self, wound_area, blood_area, blood_ratio):
        if self.model_bundle is not None:
            model = self.model_bundle["model"]
            feature_columns = self.model_bundle["feature_columns"]

            feature_data = {
                "wound_area": wound_area,
                "blood_area": blood_area,
                "blood_ratio": blood_ratio
            }

            X = [[feature_data[col] for col in feature_columns]]
            prediction = model.predict(X)[0]
            return prediction

        # Fallback jika model belum ada
        if blood_ratio < 0.10:
            return "ringan"
        elif blood_ratio <= 0.30:
            return "sedang"
        else:
            return "berat"

    def create_overlay(self, image_bgr, wound_mask, blood_mask):
        overlay = image_bgr.copy()

        # Hijau untuk wound
        overlay[wound_mask > 0] = [0, 255, 0]

        # Merah untuk blood
        overlay[blood_mask > 0] = [0, 0, 255]

        result = cv2.addWeighted(image_bgr, 0.65, overlay, 0.35, 0)

        return result

    def show_image(self, image_bgr, target_label):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)

        image_pil.thumbnail((480, 320))

        image_tk = ImageTk.PhotoImage(image_pil)

        target_label.configure(image=image_tk)
        target_label.image = image_tk


if __name__ == "__main__":
    root = tk.Tk()
    app = WoundDetectionApp(root)
    root.mainloop()