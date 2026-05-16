# Prototype Analisis Luka Berdarah

Project ini dibuat untuk tahap awal penelitian **analisis citra luka berdarah**.
Versi awal proyek Anda masih **tanpa training** dan berbasis aturan. Pada pengembangan ini, saya tambahkan:

1. **Pipeline analisis 1 gambar** seperti sebelumnya.
2. **Batch processing** untuk banyak gambar dalam satu folder.
3. **Ekstraksi fitur klasik** dari hasil segmentasi.
4. **Starter notebook training** untuk baseline klasifikasi tingkat luka.
5. Template **CSV label manual** agar data Anda mulai siap dilatih.

## Isi proyek sekarang

```text
project_luka_ai_tahap_awal/
├─ app.py
├─ batch_analyze.py
├─ requirements.txt
├─ README.md
├─ models/
├─ data/
│  ├─ raw/
│  ├─ labels/
│  │  └─ labels_template.csv
│  ├─ results/
│  └─ batch_results/
├─ notebooks/
│  ├─ 01_pipeline_demo.ipynb
│  └─ 02_training_starter.ipynb
└─ src/
   ├─ classifier.py
   ├─ config.py
   ├─ dataset_builder.py
   ├─ features.py
   ├─ io_utils.py
   ├─ mask_utils.py
   ├─ measurement.py
   ├─ pipeline.py
   ├─ preprocess.py
   ├─ roi_selection.py
   ├─ segment_blood.py
   ├─ segment_wound.py
   ├─ training.py
   └─ visualize.py
```

## 1) Menjalankan analisis 1 gambar

```bash
python app.py --image data/raw/sample_synthetic_wound.png --show
```

## 2) Menjalankan analisis batch untuk folder gambar

Simpan seluruh gambar Anda ke `data/raw/`, lalu jalankan:

```bash
python batch_analyze.py --input-dir data/raw --output-dir data/batch_results
```

Hasil yang didapat:
- overlay per gambar
- mask luka per gambar
- mask darah per gambar
- file `dataset_features.csv`

## 3) Menyiapkan label manual

Buka file:

```text
data/labels/labels_template.csv
```

Lalu isi kolom `severity_label` dengan salah satu label berikut:
- `ringan`
- `sedang`
- `berat`

Contoh:

```csv
filename,severity_label,notes
img_001.jpg,ringan,
img_002.jpg,sedang,
img_003.jpg,berat,
```

## 4) Menjalankan starter training notebook

Buka notebook berikut di Jupyter / VS Code:

```text
notebooks/02_training_starter.ipynb
```

Notebook tersebut akan:
- memproses semua gambar dalam folder
- membuat dataset fitur
- membaca label manual
- mengevaluasi baseline classifier dengan cross-validation
- menyimpan model ke folder `models/`

## Penjelasan metodologi

### Klasifikasi saat ini
Ada dua level klasifikasi di proyek ini:

1. **Rule-based baseline lama**
   - masih memakai rasio area darah terhadap area luka
   - cocok untuk baseline paling awal

2. **Baseline training baru**
   - memakai fitur klasik hasil segmentasi
   - dilatih dengan `RandomForestClassifier`
   - cocok untuk dataset kecil sebagai proof of concept

### Segmentasi saat ini
Segmentasi masih memakai:
- **GrabCut** untuk area luka
- **HSV + dominasi merah** untuk area darah

Ini **belum deep learning segmentation**.
Untuk menuju segmentasi model AI sungguhan, Anda perlu:
1. kumpulkan lebih banyak gambar nyata
2. buat mask anotasi manual
3. gunakan model seperti **U-Net** / **YOLOv8-seg** / **DeepLabV3**

## Catatan penting penelitian

- Ambang klasifikasi di `src/config.py` masih bersifat awal.
- Dataset yang Anda kirim saat ini hanya berisi **1 gambar sample sintetis**.
- Jika Anda memang punya **10 gambar asli**, letakkan semuanya di `data/raw/`.
- Dengan **10 gambar**, training masih sangat awal dan belum kuat untuk publikasi atau deployment final.
- Tahap yang paling masuk akal sekarang adalah:
  1. rapikan dataset
  2. isi label manual
  3. jalankan baseline training
  4. kumpulkan anotasi segmentasi
  5. baru lanjut ke model deep learning

## Arah integrasi ke IoT

Untuk integrasi IoT, saran awal yang aman:

**Perangkat**
- Kamera: ESP32-CAM atau kamera USB
- Edge processor: Raspberry Pi / Jetson / mini PC
- Dashboard / cloud: MQTT broker + database + web dashboard

**Arsitektur sederhana**
1. Kamera mengambil gambar luka.
2. Gambar dikirim ke edge device.
3. Edge device menjalankan pipeline Python ini.
4. Hasil dikirim sebagai JSON ke dashboard / server.
5. Dashboard menampilkan prediksi tingkat luka dan ringkasan metrik.

ESP32-CAM sendiri biasanya **kurang cocok** untuk menjalankan pipeline OpenCV berat seperti GrabCut. Karena itu, lebih realistis jika ESP32-CAM hanya dipakai untuk **capture**, sedangkan inferensi dikerjakan di **Raspberry Pi atau Jetson**.


## 5) Menjalankan server penerima gambar dari ESP32

File baru yang ditambahkan:

```text
server_esp32.py
```

Fungsi file ini:
- menerima JPEG dari ESP32 melalui HTTP POST
- menyimpan gambar ke `data/esp32_uploads/raw/`
- menjalankan pipeline analisis yang sudah ada
- jika file model `.pkl` tersedia di `models/`, server akan mencoba memakainya
- jika model belum ada, server akan memakai hasil `pseudo_label_rule_based` sebagai fallback

Jalankan server dengan:

```bash
python server_esp32.py --host 0.0.0.0 --port 5000
```

Setelah server aktif, cek di browser laptop:

```text
http://127.0.0.1:5000/
```

Kalau laptop Anda memiliki IP misalnya `192.168.1.100`, maka URL yang dipasang di Arduino/ESP32 adalah:

```cpp
const char* serverUrl = "http://192.168.1.100:5000/upload";
```

Balasan server akan berbentuk JSON, misalnya:

```json
{
  "status": "ok",
  "label": "ringan",
  "prediction_source": "trained_model",
  "metrics": {
    "wound_pixels": 1234,
    "blood_pixels": 456,
    "blood_ratio": 0.37,
    "blood_percentage": 37.0
  }
}
```
