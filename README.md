# Pengenal Huruf BISINDO dari Webcam

Prototipe pengenal huruf BISINDO (**C, E, I, L, O, U, V**) secara real-time.

**Alur:** webcam → MediaPipe (21 titik tangan) → 42 fitur → SVM → smoothing

## Menjalankan

Butuh Python 3.12 dan webcam. Saat pertama kali jalan perlu internet.

```bash
python3.12 -m venv .venv
source .venv/bin/activate 
pip install -r requirements.txt
python realtime.py
```

Gunakan satu tangan dan tahan bentuknya sampai huruf masuk ke **Kata**.
`Backspace` hapus, `c` kosongkan, `q`/`ESC` keluar.

## Melatih ulang

```bash
python collect_data.py --person nama
python check_data.py
python train.py
python evaluate_person.py
```

## Hasil

Akurasi antar orang:

| Latih → uji | Random Forest | SVM |
|---|---|---|
| Orang 1 → 2 | 0,996 | 0,998 |
| Orang 2 → 1 | ≈ 0,95 | ≈ 0,92 |

## Keterbatasan

Hanya satu tangan dan bentuk statis, data dari tiga orang.

## Referensi BISINDO

[Pusbisindo](https://www.pusbisindo.org/)