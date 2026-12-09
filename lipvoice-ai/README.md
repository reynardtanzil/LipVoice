# LIPVOICE AI 👄🔊
**Adaptive Indonesian Visual Speech Recognition for Assistive Communication**
*Giving a voice to those who cannot speak.*

LIPVOICE AI membaca **gerakan bibir** dari kamera, mengubahnya menjadi **kalimat Bahasa Indonesia**, lalu
mengucapkannya dengan **Text-to-Speech**. Ditujukan untuk orang dengan hambatan bicara yang masih
mampu mengartikulasikan gerakan mulut.

```mermaid
flowchart LR
    A["Webcam"] --> B["MediaPipe Face Landmarker<br/>(+ YOLO opsional)"]
    B --> C["Mouth ROI 96x96<br/>disejajarkan + CLAHE"]
    B --> D["40 landmark bibir<br/>posisi + kecepatan"]
    C --> E["3D-CNN + ResNet-18"]
    D --> F["MLP landmark"]
    E --> G["Fusi"]
    F --> G
    G --> H["BiGRU / Transformer / TCN"]
    H --> I["CTC karakter"]
    I --> J["Beam search + LM karakter<br/>+ koreksi frasa"]
    J --> K["TTS Bahasa Indonesia"]
```

---

## Struktur repo

```
lipvoice-ai/
├── configs/default.yaml        # semua hyperparameter & path
├── data/sentences_id.txt       # korpus kalimat (prompt rekaman, LM, frasa cepat)
├── lipvoice/                   # paket inti
│   ├── roi.py                  # MediaPipe (+YOLO) -> Mouth ROI & fitur landmark, MAR
│   ├── video.py                # baca video + resample 25 fps
│   ├── data.py                 # dataset, augmentasi, split speaker-independent
│   ├── model.py                # 3D-CNN+ResNet18 + landmark + BiGRU/Transformer/TCN + CTC
│   ├── trainer.py              # loop training & evaluasi
│   ├── decoding.py             # greedy, prefix beam search + LM, koreksi frasa
│   ├── inference.py            # LipReader: ROI -> kalimat + confidence
│   ├── tts.py                  # MMS-TTS / gTTS / pyttsx3
│   ├── metrics.py, text.py, config.py
├── scripts/
│   ├── download_models.py      # unduh face_landmarker.task
│   ├── record_dataset.py       # perekam dataset via webcam
│   ├── preprocess.py           # video -> npz + manifest.csv
│   ├── build_lm.py             # LM n-gram karakter
│   ├── train.py                # training
│   ├── evaluate.py             # WER/CER/SentAcc + latensi/FPS/ukuran model
│   ├── personalize.py          # adaptasi per pengguna
│   ├── realtime_demo.py        # demo kamera -> suara
│   └── export_onnx.py          # deployment
└── tests/                      # pytest (decoder, ROI, video, smoke test end-to-end)
```

---

## 1. Instalasi

```bash
git clone https://github.com/<username>/lipvoice-ai.git
cd lipvoice-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # GPU: pasang torch versi CUDA dari pytorch.org
python scripts/download_models.py                      # -> models/face_landmarker.task
pytest -q                                              # cek instalasi
```

## 2. Kumpulkan dataset Bahasa Indonesia

Belum ada dataset lip reading Bahasa Indonesia publik yang besar, jadi kita rekam sendiri.

```bash
python scripts/record_dataset.py --speaker spk01 --repeats 3 --shuffle
```
- Kalimat dari `data/sentences_id.txt` tampil di layar → tekan **SPASI** → gerakkan bibir → **SPASI** lagi.
- Hasil: `data/raw/spk01/spk01_0000.mp4` + `.txt`.
- Target awal: **≥ 10 pembicara × 115 kalimat × 3 ulangan** (± 3.400 klip). Variasikan pencahayaan,
  jarak kamera, sudut wajah, kacamata/kumis/hijab.
- Data video lain juga bisa: taruh di `data/raw/<speaker>/<clip>.mp4` + transkrip `<clip>.txt`.

> ⚠️ **Privasi**: video wajah adalah data biometrik. Minta persetujuan tertulis (informed consent),
> simpan lokal/terenkripsi, dan jangan commit `data/` ke GitHub (sudah di-`.gitignore`).

## 3. Preprocessing

```bash
python scripts/preprocess.py
# Eksperimen hybrid YOLO + MediaPipe (butuh ultralytics & bobot YOLO-face):
python scripts/preprocess.py preprocess.yolo_weights=models/yolov8n-face.pt paths.processed_dir=data/processed_yolo
```
Setiap video → `roi` (T×96×96, grayscale, disejajarkan & dinormalisasi cahaya dengan CLAHE),
`lm` (T×80, landmark bibir ternormalisasi), plus `valid_ratio` (proporsi frame dengan wajah terdeteksi).

## 4. Language model & training

```bash
python scripts/build_lm.py                       # -> models/char_lm.json
python scripts/train.py data.split.val_speakers=[spk09] data.split.test_speakers=[spk10]
```
Override apa pun dari config dengan `key=value`, contoh:
```bash
python scripts/train.py model.temporal=transformer paths.output_dir=runs/transformer
```
Hasil: `runs/<nama>/best.pt`, `last.pt`, `train_log.jsonl`, `split.json`.

**Tips data sedikit:** pretrain pada LRS3/LRW (Bahasa Inggris, perlu lisensi BBC) lalu
`train.init_checkpoint=runs/pretrain/best.pt train.freeze_frontend_epochs=5`. Front-end visual
(bentuk bibir) dapat ditransfer, head karakter dilatih ulang untuk Bahasa Indonesia.

## 5. Evaluasi

```bash
python scripts/evaluate.py --checkpoint runs/baseline/best.pt --split test
```
Melaporkan WER, CER, Sentence Accuracy untuk 4 mode decoding (greedy, beam, beam+LM,
beam+LM+frasa), per pembicara, plus latensi, FPS model, jumlah parameter & ukuran. Disimpan ke `eval_test.json`.

## 6. Personalisasi per pengguna

```bash
python scripts/record_dataset.py --speaker user_budi --repeats 2
python scripts/preprocess.py
python scripts/personalize.py --checkpoint runs/baseline/best.pt --speaker user_budi
```
Mencetak WER **sebelum vs sesudah** adaptasi.

## 7. Demo real-time (kamera → suara)

```bash
python scripts/realtime_demo.py --checkpoint runs/baseline/best.pt                 # SPASI = bicara
python scripts/realtime_demo.py --checkpoint runs/baseline/best.pt --trigger auto  # otomatis
python scripts/realtime_demo.py --checkpoint runs/baseline/best.pt --tts pyttsx3   # TTS offline OS
```
Prediksi dengan confidence di bawah `realtime.min_confidence` **tidak diucapkan**; pengguna diminta
mengulang (lebih aman daripada mengucapkan kalimat yang salah).

## 8. Deployment

```bash
python scripts/export_onnx.py --checkpoint runs/transformer/best.pt --out models/lipvoice.onnx
```

---

## Rancangan eksperimen

| # | Eksperimen | Cara menjalankan |
|---|---|---|
| E1 | **MediaPipe vs YOLO+MediaPipe** | preprocess dua kali (`preprocess.yolo_weights`), train dengan `paths.processed_dir` berbeda |
| E2 | **RGB Mouth ROI vs landmark vs fusi** | `model.use_video=false` / `model.use_landmarks=false` / keduanya `true` |
| E3 | **BiGRU vs Transformer vs TCN** | `model.temporal=bigru|transformer|tcn` |
| E4 | **Dampak LM & koreksi frasa** (viseme ambiguity) | otomatis di `evaluate.py` (4 mode decoding) |
| E5 | **Adaptive lighting** | `preprocess.clahe=false` + `data.augment.lighting=0` vs default; uji pada subset gelap/backlight |
| E6 | **Occlusion robustness** | `data.augment.occlusion=0` vs default; uji dengan klip yang ditutup sebagian |
| E7 | **Personalisasi** | `personalize.py` → Δ WER sebelum/sesudah |
| E8 | **Efisiensi real-time** | latensi/FPS/ukuran di `evaluate.py`, CPU vs GPU, ONNX |

Gunakan **split speaker-independent** (pembicara test tidak pernah muncul di training) untuk
menghindari data leakage. Laporkan rata-rata ± std dari ≥ 3 seed (`seed=...`).

**Metrik:** WER, CER, Sentence Accuracy, latensi (ms), FPS, parameter (M), ukuran (MB).

## Kaitan dengan novelty

| Novelty | Implementasi di kode |
|---|---|
| Adaptive Lip Reading (cahaya, jarak, sudut) | ROI disejajarkan ke garis mata & diskalakan oleh lebar mulut (`roi.py`), CLAHE, augmentasi cahaya/gamma |
| Dynamic Lip Movement Analysis | fitur landmark + delta antar-frame (`LandmarkBranch`), 3D-CNN stem |
| Context-Aware Sentence Reconstruction | prefix beam search + LM karakter + rerank/snap leksikon (`decoding.py`) |
| Personalized Adaptation | `personalize.py` (front-end beku, encoder di-fine-tune) |
| Occlusion-Robust | augmentasi occlusion & time-mask, interpolasi frame yang gagal deteksi |
| Lightweight Real-Time | ROI 88×88 grayscale, opsi TCN/Transformer kecil, ekspor ONNX |

## Keterbatasan yang perlu dipahami

- **Viseme ambiguity**: /p/, /b/, /m/ (juga /f/–/v/, /t/–/d/–/n/) tampak hampir sama di bibir. Model
  karakter murni akan sering salah di sini; LM & korpus frasa sangat membantu, terutama untuk
  kosakata komunikasi sehari-hari yang terbatas.
- **Akurasi bergantung data**. Tidak ada angka akurasi yang bisa diklaim sebelum eksperimen.
  Kosakata terbatas (frasa cepat) jauh lebih realistis dicapai daripada kalimat bebas.
- Pengguna dengan gangguan motorik bibir/wajah mungkin tidak menghasilkan gerakan yang terbaca.
- Bukan alat medis; untuk kondisi darurat sediakan juga jalur komunikasi lain.

## Lisensi
MIT — lihat `LICENSE`. Dataset pihak ketiga (GRID, LRW, LRS2/3) memiliki lisensi masing-masing.
