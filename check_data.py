import sys
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = "data/landmarks.csv"
FEATS = [f"f{i}" for i in range(42)]
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
               (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

problems = 0


def check(cond, ok_msg, bad_msg, warn_only=False):
    global problems
    if cond:
        print(f"[OK]     {ok_msg}")
    else:
        tag = "[CEK]   " if warn_only else "[GAGAL] "
        print(f"{tag} {bad_msg}")
        if not warn_only:
            problems += 1


df = pd.read_csv(PATH)
print(f"Bentuk data: {df.shape[0]} baris x {df.shape[1]} kolom\n")

# 1. Struktur
expected = ["person", "label"] + FEATS
check(list(df.columns) == expected,
      "Header benar (person, label, f0..f41)",
      f"Header tidak sesuai. Kolom awal: {list(df.columns)[:4]}")
if list(df.columns) != expected:
    print("\nHeader salah, hentikan pemeriksaan. Hapus file dan rekam ulang.")
    sys.exit(1)

# 2. Nilai kosong dan tipe data
X = df[FEATS].apply(pd.to_numeric, errors="coerce")
check(not X.isna().any().any(), "Semua fitur berupa angka, tidak ada nilai kosong",
      "Ada nilai kosong atau bukan angka pada kolom fitur")
X = X.fillna(0).values

# 3. Label dan nama orang
labels_ok = df["label"].astype(str).str.fullmatch(r"[A-Z]").all()
check(labels_ok, "Semua label berupa satu huruf kapital", "Ada label yang bukan satu huruf kapital")
print("   Label   :", sorted(df["label"].unique()))
print("   Person  :", sorted(df["person"].unique()), "(pastikan tidak ada ejaan ganda)\n")

# 4. Normalisasi fitur
check(np.abs(X).max() <= 1.0001, "Nilai fitur berada dalam rentang [-1, 1]",
      f"Nilai fitur di luar [-1, 1], maksimum = {np.abs(X).max():.3f}")
check(np.allclose(X[:, :2], 0, atol=1e-6), "Titik pergelangan tangan (f0, f1) = (0, 0)",
      "Titik pergelangan tangan tidak 0, normalisasi mungkin salah")

# 5. Jumlah sampel
counts = df.groupby(["person", "label"]).size().unstack(fill_value=0)
print("\nJumlah sampel per orang dan huruf:")
print(counts.to_string(), "\n")
per_label = df["label"].value_counts()
check(per_label.min() >= 100, f"Setiap huruf punya >= 100 sampel (minimum {per_label.min()})",
      f"Ada huruf dengan sampel < 100: {per_label[per_label < 100].to_dict()}", warn_only=True)
check(per_label.max() <= 2 * per_label.min(), "Jumlah sampel antar huruf cukup seimbang",
      f"Jumlah sampel timpang: {per_label.to_dict()}", warn_only=True)

# 6. Duplikat
dup = df.duplicated(subset=FEATS).mean()
check(dup < 0.01, f"Duplikat baris wajar ({dup:.1%})", f"Banyak baris duplikat ({dup:.1%})", warn_only=True)

# 7. Variasi per huruf (tangan tidak boleh 'beku' sempurna)
print("\nVariasi data per huruf (rata-rata simpangan baku fitur):")
means = {}
for lab, g in df.groupby("label"):
    v = g[FEATS].values
    means[lab] = v.mean(axis=0)
    s = v.std(axis=0).mean()
    check(s >= 0.005, f"{lab}: variasi {s:.3f}", f"{lab}: variasi sangat kecil ({s:.4f}), data mungkin terlalu seragam", warn_only=True)

# 8. Pasangan huruf yang paling mirip
print("\nPasangan huruf yang bentuk rata-ratanya paling dekat (kandidat tertukar):")
pairs = sorted(((np.linalg.norm(means[a] - means[b]), a, b) for a, b in combinations(means, 2)))
for d, a, b in pairs[:5]:
    print(f"   {a}-{b}: jarak {d:.3f}")

# 9. Gambar bentuk rata-rata tiap huruf
labs = sorted(means)
n = len(labs)
cols = min(n, 4)
rows = int(np.ceil(n / cols))
fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, lab in zip(axes.flat, labs):
    pts = means[lab].reshape(21, 2)
    for a, b in CONNECTIONS:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], "-", color="tab:blue", lw=1.5)
    ax.scatter(pts[:, 0], pts[:, 1], s=12, color="tab:red")
    ax.set_title(lab)
    ax.set_aspect("equal")
    ax.invert_yaxis()  # koordinat gambar: y ke bawah
    ax.axis("off")
plt.tight_layout()
plt.savefig("reports/data_check.png", dpi=130)
print("\nGambar bentuk rata-rata tiap huruf: reports/data_check.png")

print("\nHASIL:", "ada masalah yang perlu diperbaiki" if problems else "tidak ada kegagalan (cek juga baris [CEK] bila ada)")