# Fungsi-fungsi yang dipakai bersama oleh pelatihan dan aplikasi
import math

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# nomor titik wajah dari MediaPipe (total ada 478 titik)
DAHI_ATAS, DAGU = 10, 152
MATA_KIRI, MATA_KANAN = 33, 263  # sudut luar mata (kiri/kanan di foto)
PIPI = (234, 454)
PELIPIS = (127, 356)
DAHI = (54, 284)
RAHANG = (172, 397)
RAHANG_BAWAH = (150, 379)
UJUNG_DAGU = (148, 377)
PANGKAL_HIDUNG, BAWAH_HIDUNG = 168, 2
GARIS_WAJAH = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]


def buat_detektor():
    opsi = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="face_landmarker.task"),
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(opsi)


def cari_titik_wajah(detektor, foto):
    """foto: gambar RGB. Hasil: posisi titik wajah (piksel), atau None kalau wajah tidak ada."""
    gambar = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(foto))
    hasil = detektor.detect(gambar)
    if not hasil.face_landmarks:
        return None
    tinggi, lebar = foto.shape[:2]
    return np.array([[t.x * lebar, t.y * tinggi] for t in hasil.face_landmarks[0]])


def kemiringan_mata(titik):
    """Sudut kemiringan kepala (radian) dilihat dari garis kedua mata."""
    dx, dy = titik[MATA_KANAN] - titik[MATA_KIRI]
    return math.atan2(dy, dx)


def sudut(a, tengah, b):
    """Besar sudut (derajat) di titik 'tengah'."""
    u, v = a - tengah, b - tengah
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(np.clip(cos, -1, 1)))


def hitung_fitur(titik):
    """Ubah titik wajah menjadi angka-angka (fitur) untuk model."""
    # 1. luruskan wajah dulu supaya garis mata mendatar
    s = -kemiringan_mata(titik)
    putar = np.array([[math.cos(s), -math.sin(s)], [math.sin(s), math.cos(s)]])
    p = (titik - titik.mean(axis=0)) @ putar.T

    def jarak(i, j):
        return np.linalg.norm(p[i] - p[j])

    panjang = jarak(DAHI_ATAS, DAGU)
    pipi = jarak(*PIPI)

    # 2. dua belas rasio dan sudut wajah (dibagi supaya tidak tergantung ukuran foto)
    fitur = {
        "r_panjang_pipi": panjang / pipi,
        "r_dahi_pipi": jarak(*DAHI) / pipi,
        "r_rahang_pipi": jarak(*RAHANG) / pipi,
        "r_rahang_dahi": jarak(*RAHANG) / jarak(*DAHI),
        "r_pelipis_pipi": jarak(*PELIPIS) / pipi,
        "r_rahangbawah_pipi": jarak(*RAHANG_BAWAH) / pipi,
        "r_dagu_pipi": jarak(*UJUNG_DAGU) / pipi,
        "r_dagu_rahang": jarak(*UJUNG_DAGU) / jarak(*RAHANG),
        "r_wajahbawah": jarak(BAWAH_HIDUNG, DAGU) / panjang,
        "r_wajahatas": jarak(DAHI_ATAS, PANGKAL_HIDUNG) / panjang,
        "sudut_rahang": (
            sudut(p[PIPI[0]], p[RAHANG[0]], p[DAGU])
            + sudut(p[PIPI[1]], p[RAHANG[1]], p[DAGU])
        )
        / 2,
        "sudut_dagu": sudut(p[RAHANG[0]], p[DAGU], p[RAHANG[1]]),
    }

    # 3. bentuk garis luar wajah (36 titik, masing-masing x dan y)
    garis = (p[GARIS_WAJAH] - p[GARIS_WAJAH].mean(axis=0)) / pipi
    for nomor, (x, y) in enumerate(garis):
        fitur[f"kx{nomor:02d}"] = x
        fitur[f"ky{nomor:02d}"] = y
    return fitur


# kelompok titik fitur untuk digambar: (nama, daftar nomor titik, warna RGB)
KELOMPOK_FITUR = [
    ("Garis luar wajah (36 titik)", GARIS_WAJAH, (255, 200, 60)),
    ("Pipi", PIPI, (230, 60, 60)),
    ("Pelipis", PELIPIS, (60, 130, 230)),
    ("Dahi", DAHI, (60, 190, 110)),
    ("Rahang", RAHANG, (170, 90, 220)),
    ("Rahang bawah", RAHANG_BAWAH, (240, 120, 200)),
    ("Ujung dagu", UJUNG_DAGU, (255, 140, 0)),
    (
        "Atas dahi, dagu, pangkal dan bawah hidung",
        [DAHI_ATAS, DAGU, PANGKAL_HIDUNG, BAWAH_HIDUNG],
        (0, 200, 220),
    ),
    ("Sudut mata (penentu kemiringan)", [MATA_KIRI, MATA_KANAN], (255, 255, 255)),
]


def gambar_titik(foto, titik, semua=True, fitur=True):
    """Gambar titik wajah di atas foto.

    semua : 478 titik landmark MediaPipe (kecil, abu-abu)
    fitur : titik yang benar-benar dipakai hitung_fitur (besar, berwarna)
    Hasil: salinan foto, foto asli tidak berubah.
    """
    hasil = np.ascontiguousarray(foto).copy()
    tinggi, lebar = hasil.shape[:2]
    kecil = max(1, round(min(tinggi, lebar) / 450))
    besar = kecil * 3

    if semua:
        for x, y in titik:
            cv2.circle(hasil, (int(x), int(y)), kecil, (200, 200, 200), -1, cv2.LINE_AA)
    if fitur:
        for _, nomor, warna in KELOMPOK_FITUR:
            for i in nomor:
                x, y = int(titik[i][0]), int(titik[i][1])
                cv2.circle(hasil, (x, y), besar + 1, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(hasil, (x, y), besar, warna, -1, cv2.LINE_AA)
    return hasil


def siapkan_bingkai(gambar_rgba, batas_putih=235):
    """Hapus latar putih foto produk, lalu potong pas di kacamatanya."""
    bingkai = np.array(gambar_rgba)
    sudah_transparan = (bingkai[:, :, 3] < 10).mean() > 0.05
    if not sudah_transparan:
        putih = bingkai[:, :, :3].min(axis=2) >= batas_putih
        bingkai[putih, 3] = 0
    baris, kolom = np.where(bingkai[:, :, 3] > 20)
    if len(baris) == 0:
        return None
    return bingkai[baris.min() : baris.max() + 1, kolom.min() : kolom.max() + 1]


def pasang_kacamata(foto, titik, bingkai, skala=1.0, geser=0.0):
    """Tempel bingkai ke foto, mengikuti ukuran dan kemiringan wajah."""
    lebar_wajah = np.linalg.norm(titik[PELIPIS[0]] - titik[PELIPIS[1]])
    s = kemiringan_mata(titik)
    perbesaran = lebar_wajah * skala / bingkai.shape[1]

    # perkecil dulu dengan INTER_AREA supaya garis bingkai tetap halus
    ukuran = (
        max(1, int(bingkai.shape[1] * perbesaran)),
        max(1, int(bingkai.shape[0] * perbesaran)),
    )
    kecil = cv2.resize(bingkai, ukuran, interpolation=cv2.INTER_AREA)

    # posisi: tengah-tengah kedua mata, bisa digeser naik/turun
    tujuan = (titik[MATA_KIRI] + titik[MATA_KANAN]) / 2
    tujuan = tujuan + geser * lebar_wajah * np.array([-math.sin(s), math.cos(s)])

    matriks = cv2.getRotationMatrix2D(
        (ukuran[0] / 2, ukuran[1] / 2), -math.degrees(s), 1
    )
    matriks[:, 2] += tujuan - np.array([ukuran[0] / 2, ukuran[1] / 2])
    lapisan = cv2.warpAffine(kecil, matriks, (foto.shape[1], foto.shape[0]))

    tembus = lapisan[:, :, 3:] / 255.0
    return (lapisan[:, :, :3] * tembus + foto * (1 - tembus)).astype(np.uint8)
