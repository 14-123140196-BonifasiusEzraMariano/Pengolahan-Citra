# Perubahan perbaikan overlay dan segmentasi

File ini menjelaskan perubahan yang dilakukan untuk memperbaiki hasil seperti screenshot yang teksnya terlalu besar dan overlay hijaunya menutup gambar.

## File yang diubah

### 1. `src/pipeline.py`
- Menambahkan parameter `draw_text=False` pada `analyze_image()`.
- Default baru: overlay tidak lagi ditimpa teks besar.
- Metrik tetap tersedia di `result["metrics"]` dan `result["metrics_text"]`.
- Jika ingin teks kecil di overlay, panggil:

```python
result = analyze_image(image_bgr, roi=roi, draw_text=True)
```

### 2. `src/visualize.py`
- Overlay sekarang hanya dicampur pada area mask, bukan seluruh gambar.
- Transparansi area luka dikurangi agar detail gambar asli masih terlihat.
- Area darah dibuat merah lebih tegas.
- Ditambahkan kontur kuning untuk batas luka dan kontur merah gelap untuk darah.
- Fungsi `add_text_block()` dibuat lebih kecil dan memakai background transparan.

### 3. `src/segment_wound.py`
- Segmentasi luka masih memakai GrabCut, tetapi sekarang dibatasi kandidat warna luka.
- Tujuannya agar mask hijau tidak melebar ke kulit/background terlalu banyak.
- Ditambahkan fallback berbasis warna jika GrabCut gagal.

### 4. `src/segment_blood.py`
- Threshold darah dibuat lebih toleran untuk foto kamera nyata.
- Darah merah terang dan darah gelap/coklat kemerahan ikut dipertimbangkan.
- Darah tetap dibatasi di dalam area luka jika `wound_mask` tersedia.

### 5. `app.py`
- Default gambar diganti ke file yang ada: `data/raw/luka001.jpg`.
- Ditambahkan opsi `--draw-text`.
- Tanpa `--draw-text`, overlay hasil tidak tertutup tulisan.
- `matplotlib` dibuat lazy import, sehingga aplikasi command line tidak perlu memuat plotting kalau tidak memakai `--show`.

### 6. `notebooks/01_pipeline_demo.ipynb`
- Cell demo diubah agar memanggil `analyze_image(..., draw_text=False)`.
- Tampilan overlay diberi judul dengan persentase darah, bukan teks besar di atas gambar.

## Catatan penting

Perubahan ini masih merupakan baseline berbasis threshold dan GrabCut, belum training deep learning. Untuk hasil penelitian yang lebih kuat, tetap disarankan membuat mask manual dengan Labelme lalu melatih model segmentasi.
