# LANGKAH 1: ubah foto-foto wajah menjadi tabel angka (data/fitur_wajah.csv)
# Hanya perlu dijalankan kalau datasetnya diganti. CSV-nya sudah disediakan.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from fungsi import buat_detektor, cari_titik_wajah, hitung_fitur

if len(sys.argv) < 2:
    sys.exit("Cara pakai: python 1_ekstraksi_fitur.py <folder face_gabungan_bersih>")

folder = Path(sys.argv[1])
detektor = buat_detektor()
data = []

# susunan folder: train/heart/foto.jpg, valid/..., test/...
for bagian in ["train", "valid", "test"]:
    for bentuk in ["heart", "oblong", "round"]:
        for file in sorted((folder / bagian / bentuk).glob("*.jpg")):
            foto = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
            titik = cari_titik_wajah(detektor, foto)
            if titik is None:
                continue
            baris = {"file": file.name, "split": bagian, "label": bentuk}
            baris.update(hitung_fitur(titik))
            data.append(baris)
        print(bagian, bentuk, "selesai")

if not data:
    sys.exit("Tidak ada foto yang terbaca. Periksa lagi lokasi foldernya.")

pd.DataFrame(data).to_csv("data/fitur_wajah.csv", index=False)
print("Jumlah data:", len(data))
