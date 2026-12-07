# Pengukuran Jarak, Tinggi Orang, dan Dimensi Objek dengan Stereo Camera vs Mono Camera

Proyek ini mengimplementasikan sistem **kalibrasi stereo camera**, **pelacakan (*tracking*) real-time**, dan **pengukuran jarak serta dimensi fisik (cm)** pada orang dan objek yang dipegang selama video berjalan, hanya menggunakan **OpenCV (`cv2`)** dan **NumPy (`numpy`)**, lengkap dengan pembanding **satu kamera (mono)**.

---

## 1. Tujuan Proyek
1. Melakukan kalibrasi kamera stereo (*intrinsic*, *extrinsic*, dan *rectification*) menggunakan papan catur (*chessboard*).
2. Menghitung peta kedalaman (*disparity map* $\rightarrow$ jarak $Z$) untuk mengukur jarak dan ukuran nyata benda/orang dalam satuan **sentimeter (cm)**.
3. Melacak **orang** dan **objek yang dipegang** secara terus-menerus selama video berjalan meskipun subjek berpindah posisi, mendekat/menjauh, atau memutar objek.
4. Membandingkan hasil pengukuran **stereo camera** (jarak & ukuran cm terukur) dengan **mono camera** (hanya ukuran piksel, jarak & ukuran cm tidak dapat ditentukan).

---

## 2. Video Rekaman & Hasil Output

Seluruh file video rekaman asli, hasil pelacakan stereo, dan hasil pelacakan mono tersedia langsung di repositori ini:

| Jenis File | Deskripsi | Tautan File |
| :--- | :--- | :--- |
| **Video Rekaman Asli (Kiri)** | Rekaman kamera kiri (`1920x1080`, `30 fps`, `213 frame`) | [video/left_1.avi](video/left_1.avi) |
| **Video Rekaman Asli (Kanan)** | Rekaman kamera kanan (`1920x1080`, `30 fps`, `213 frame`) | [video/right_1.avi](video/right_1.avi) |
| **Video Hasil Stereo Tracking** | Rekaman hasil pelacakan & pengukuran real-time (`cm`) | [hasil_1.avi](hasil_1.avi) |
| **Video Hasil Mono Tracking** | Rekaman pembanding satu kamera (piksel saja, `Z:X \| cm:X`) | [mono_auto_1.avi](mono_auto_1.avi) |
| **Data Pengukuran Stereo (Video)** | Data `Z`, `tinggi`, dan `panjang` per frame (`132 frame`) | [hasil_1.csv](hasil_1.csv) |
| **Data Pengukuran Stereo (1 Frame)** | Data pengukuran klik titik manual pada 1 frame | [titik_1.csv](titik_1.csv) |
| **Data Pengukuran Mono (Video)** | Data lebar/tinggi piksel per frame (`133 frame`) | [mono_auto_1.csv](mono_auto_1.csv) |

---

## 3. Prinsip Kerja & Arsitektur Program

### Alur Pipeline
1. **[capture.py](capture.py)** — Mengambil pasangan gambar kalibrasi papan catur kiri–kanan secara otomatis saat diam serta merekam pasangan video stereo (`video/left_*.avi` dan `video/right_*.avi`).
2. **[calibrate.py](calibrate.py)** — Melakukan kalibrasi intrinsik tiap kamera (`cv2.calibrateCamera`), kalibrasi stereo (`cv2.stereoCalibrate`), dan *rectification* (`cv2.stereoRectify` + `cv2.initUndistortRectifyMap`), lalu menyimpan parameter ke [stereo_params.npz](stereo_params.npz) serta bukti garis epipolar [rectification_check.png](rectification_check.png).
3. **[measure2.py](measure2.py)** — Menghitung peta *disparity* menggunakan `cv2.StereoSGBM_create` (`SCALE = 0.5`) dan mengubahnya menjadi jarak & dimensi nyata:
   $$Z = \frac{f \cdot B}{d}, \qquad X = \frac{(u - c_x) \cdot Z}{f}, \qquad Y = \frac{(v - c_y) \cdot Z}{f}, \qquad \text{Ukuran (cm)} = \frac{\text{piksel} \cdot Z}{f}$$
   Tersedia 2 mode:
   - **Mode Klik 1 Frame (`click_mode`)**: mengukur 3 titik (acuan jarak di permukaan + 2 ujung benda) dengan kaca pembesar piksel.
   - **Mode Video Otomatis (`automatic`)**: melacak dan mengukur orang + objek di setiap frame selama video berjalan:
     - **`PersonTracker`**: memprediksi pergeseran orang menggunakan *optical flow* Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`), lalu mensegmentasi tubuh pada jendela adaptif berbasis kedalaman terakhir (`TOL_ORANG = 30 cm`).
     - **`ObjectTracker`**: menggabungkan *optical flow* Lucas-Kanade, *template matching* multi-skala adaptif terhadap perubahan jarak $Z$, dan model probabilitas warna *foreground-vs-background* (`HSV`) untuk memisahkan objek dari tangan dan pakaian, diikuti kompensasi halo `StereoSGBM`, pemangkasan tonjolan jari (`trim_span`), serta pengukuran dimensi berorientasi (`cv2.minAreaRect`).
4. **[mono.py](mono.py)** — Program pembanding **satu kamera** (hanya memakai kamera kiri setelah *undistort*). Mendukung pengukuran 1 frame dan pelacakan visual kontinu (`MonoVisualTracker`), hanya menampilkan ukuran piksel sementara jarak dan cm ditandai `X`.

---

## 4. Hasil Kalibrasi Stereo

Kalibrasi dilakukan menggunakan papan catur pola sudut dalam `9 x 6` dengan ukuran sisi kotak `2.5 cm`.

| Parameter Kalibrasi | Nilai Terukur |
| :--- | :--- |
| Pasangan Gambar Valid | `30 / 30` pasangan (`calib/left` & `calib/right`) |
| Resolusi Gambar | `1920 x 1080` piksel |
| Panjang Fokus Terrektifikasi ($f$) | `1850.50` piksel |
| Titik Utama ($c_x, c_y$) | `(782.35, 577.81)` piksel |
| *Baseline* Stereo ($B$) | `11.20` cm |
| Rata-rata Error Baris Vertikal (*Rectification*) | `0.979` piksel |

![Verifikasi Rectification](rectification_check.png)

---

## 5. Hasil Pengukuran & Evaluasi

Subjek pengamatan adalah 1 orang (**tinggi asli `173 cm`**) yang memegang kotak teh (**panjang `13 cm`**, **lebar `7.5 cm`**, **tinggi `7.5 cm`**).

### A. Pengukuran Stereo — Mode Klik 1 Frame ([titik_1.csv](titik_1.csv))

| Besaran | Hasil Ukur (cm) | Ukuran Asli (cm) | Error (%) | Jarak Terukur $Z$ (cm) |
| :--- | :---: | :---: | :---: | :---: |
| `tinggi_orang` | `173.7` | `173` | `0.4%` | `333.7` |
| `panjang_objek` | `13.8` | `13` | `6.5%` | `304.9` |
| `lebar_objek` | `7.6` | `7.5` | `1.3%` | `305.4` |

### B. Pengukuran Stereo — Mode Pelacakan Video Otomatis ([hasil_1.csv](hasil_1.csv))

Pengujian dilakukan pada `133 frame` video berjalan (dari frame ke-80 hingga akhir video) saat subjek berjalan mendekat ke arah kamera (`132/133` frame terukur kedua target).

| Besaran | Median (cm) | Std (cm) | Ukuran Asli (cm) | Error (%) |
| :--- | :---: | :---: | :---: | :---: |
| `jarak_orang` | `300.7` | `29.7` | - | - |
| `tinggi_orang` | `156.5` | `34.6` | `173` | `9.5%` |
| `jarak_objek` | `252.6` | `69.0` | - | - |
| `panjang_objek` | `13.1` | `4.2` | `13` | `1.1%` |
| `tinggi_objek` | `6.7` | `3.0` | `7.5` | `11.0%` |

> **Catatan:** Nilai `tinggi_orang` memiliki variasi (`std = 34.6 cm`) karena pada bagian akhir video subjek berjalan sangat dekat ke kamera sehingga bagian kepala/kaki keluar dari batas frame. Pada frame awal ketika seluruh tubuh terlihat utuh (`hasil_frame.png`), tinggi orang terukur `181.1 cm` pada jarak `343 cm` dan objek terukur `13.8 x 7.1 cm` pada jarak `304 cm`.

| Frame Awal Tracking (`Z_orang = 343 cm`) | Subjek Berjalan Mendekat (`Z_orang = 290 cm`) |
| :---: | :---: |
| ![Hasil Stereo Frame Awal](hasil_frame.png) | ![Hasil Stereo Frame Tengah](hasil_frame_mid.png) |

**Peta Disparity Stereo:**
![Disparity Map](disparity.png)

### C. Pembanding Mono Camera ([mono_auto_1.csv](mono_auto_1.csv))

Pada satu kamera, meskipun pelacakan visual berjalan pada seluruh `133 frame`, ukuran piksel berubah mengikuti jarak subjek dan tidak ada informasi kedalaman $Z$ untuk mengonversi piksel ke sentimeter (`cm`):

| Target | Lebar (piksel) | Tinggi (piksel) | Jarak (cm) | Ukuran Nyata (cm) |
| :--- | :---: | :---: | :---: | :---: |
| `orang` | `288 – 319 px` (median `319 px`) | `891 – 987 px` (median `987 px`) | `X` | `X` |
| `objek` | `84 – 129 px` (median `96 px`) | `49 – 75 px` (median `56 px`) | `X` | `X` |

![Pembanding Mono Camera](mono_1.png)

---

## 6. Cara Menjalankan Program & Daftar Tombol

### Kebutuhan Library
- Python 3
- `opencv-python` (`cv2`)
- `numpy`

### 1) Pengambilan Gambar Kalibrasi & Video (`python capture.py`)
- `a` : Nyala / mati simpan gambar chessboard otomatis
- `s` : Simpan pasangan gambar kalibrasi secara manual
- `r` : Mulai / berhenti merekam video stereo ke folder `video/`
- `q` : Keluar

### 2) Kalibrasi Stereo (`python calibrate.py`)
Menghasilkan `stereo_params.npz` dan `rectification_check.png` dari foto di `calib/left/` dan `calib/right/`.

### 3) Pengukuran Stereo (`python measure2.py` atau `python measure2.py <nomor_take>`)
- **Saat video berjalan:**
  - `spasi` : Berhenti pada frame saat ini (masuk mode klik titik)
  - `a` : Langsung masuk mode ukur & lacak otomatis (pilih kotak **ORANG** lalu **Enter**, kemudian kotak **OBJEK** lalu **Enter**)
  - `q` : Keluar
- **Saat video berhenti (mode klik titik):**
  - `1`–`5` : Pilih besaran (`1=tinggi_orang`, `2=panjang_objek`, `3=lebar_objek`, `4=tinggi_objek`, `5=tinggi_terlihat`), lalu klik 3 titik (tengah benda $\rightarrow$ ujung 1 $\rightarrow$ ujung 2)
  - `a` : Lanjut ke mode ukur & lacak otomatis mulai dari frame ini
  - `r` : Hapus hasil pengukuran titik
  - `s` : Simpan gambar hasil pengukuran titik
  - `n` : Lanjutkan pemutaran video
  - `q` : Keluar

### 4) Pembanding Satu Kamera (`python mono.py` atau `python mono.py <nomor_take>`)
- **Saat video berjalan:**
  - `spasi` : Berhenti pada frame saat ini
  - `a` : Lacak otomatis dalam piksel (pilih kotak **ORANG** lalu **OBJEK**)
  - `q` : Keluar
- **Saat video berhenti:**
  - `1`–`5` : Pilih besaran lalu klik 2 titik
  - `a` : Lacak otomatis dalam piksel mulai frame ini
  - `s` : Simpan gambar & CSV (`mono_*.png`, `mono_*.csv`)
  - `n` : Lanjutkan pemutaran video
  - `q` : Keluar

---

## 7. Kesimpulan
1. Kalibrasi stereo kamera berhasil menghasilkan parameter rektifikasi yang baik (selisih baris vertikal rata-rata `0.979 px`) sehingga jarak $Z$ dan dimensi benda dapat dihitung langsung dari citra.
2. Pada pengukuran 1 frame (`titik_1.csv`), tingkat akurasi mencapai error `0.4%` untuk tinggi orang (`173.7` vs `173 cm`), `6.5%` untuk panjang objek (`13.8` vs `13 cm`), dan `1.3%` untuk lebar objek (`7.6` vs `7.5 cm`).
3. Pada pelacakan otomatis selama video berjalan (`hasil_1.csv`), penggabungan *optical flow* Lucas-Kanade, *template matching*, model warna foreground-background, dan segmentasi kedalaman stereo berhasil menjaga kotak tetap mengikuti orang dan objek yang dipegang dengan median `panjang_objek = 13.1 cm` (error `1.1%` terhadap `13 cm`).
4. Pengujian pada kamera tunggal (`mono.py`) membuktikan bahwa tanpa informasi *disparity* dari dua sudut pandang, kamera hanya dapat mengukur dimensi dalam piksel dan tidak dapat menentukan jarak maupun ukuran fisik sebenarnya.
