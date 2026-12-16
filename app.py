# Aplikasi try-on kacamata. Jalankan dengan:  python -m streamlit run app.py
import base64
import io
import math
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from fungsi import (
    buat_detektor,
    cari_titik_wajah,
    hitung_fitur,
    kemiringan_mata,
    pasang_kacamata,
    siapkan_bingkai,
)

# kamera WebRTC seperti projek pertama. Kalau library-nya diblokir (Windows), pakai OpenCV.
try:
    from kamera import PemrosesKamera, WebRtcMode, webrtc_streamer

    PAKAI_WEBRTC = True
except ImportError:
    PAKAI_WEBRTC = False

NAMA_WAJAH = {"heart": "Hati", "oblong": "Lonjong", "round": "Bulat"}
NAMA_GAYA = {
    "round": "Bulat",
    "square": "Kotak",
    "aviator": "Aviator",
    "cat-eye": "Cat-eye",
    "rectangular": "Persegi panjang",
    "wayfarer": "Wayfarer",
}
# aturan gaya: bentuk wajah -> (sangat cocok, cukup cocok)
ATURAN = {
    "heart": (["round", "aviator"], ["wayfarer", "rectangular"]),
    "oblong": (["round", "aviator", "wayfarer"], ["square", "cat-eye"]),
    "round": (["rectangular", "square", "wayfarer"], ["cat-eye", "aviator"]),
}
WARNA = {"baik": "#4F8A5B", "sedang": "#C48A2C", "buruk": "#B5483A"}
IKON = {"baik": "✓", "sedang": "!", "buruk": "✕"}


def pastikan_tema():
    """Buat tema coklat Streamlit kalau belum ada (berlaku setelah dijalankan ulang)."""
    berkas = Path(".streamlit") / "config.toml"
    if not berkas.exists():
        berkas.parent.mkdir(exist_ok=True)
        berkas.write_text(
            '[theme]\nbase = "light"\nprimaryColor = "#6F4E37"\n'
            'secondaryBackgroundColor = "#F7F1EA"\ntextColor = "#3E2C21"\n',
            encoding="utf-8",
        )


pastikan_tema()
st.set_page_config(
    page_title="FrameFit | Virtual Try-On",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =================== potongan tampilan ===================
def html(isi):
    st.markdown(isi, unsafe_allow_html=True)


def kartu(isi, kelas=""):
    html(f'<div class="card {kelas}">{isi}</div>')


def kepala_kartu(judul, ket=""):
    html(f'<div class="kepala"><b>{judul}</b><small>{ket}</small></div>')


def batang(label, nilai):
    return (
        f'<div class="row"><span>{label}</span><span>{nilai:.0%}</span></div>'
        f'<div class="bar"><i style="width:{nilai * 100:.0f}%"></i></div>'
    )


def tampilkan(gambar, tempat=st, lebar_maks=900):
    """Tampilkan gambar dengan menanamnya langsung di halaman."""
    kecil = Image.fromarray(np.ascontiguousarray(gambar))
    kecil.thumbnail((lebar_maks, lebar_maks))
    jenis = "png" if kecil.mode == "RGBA" else "jpeg"  # png menyimpan bagian transparan
    wadah = io.BytesIO()
    kecil.save(wadah, jenis.upper())
    kode = base64.b64encode(wadah.getvalue()).decode()
    tempat.markdown(
        f'<img class="foto" src="data:image/{jenis};base64,{kode}">',
        unsafe_allow_html=True,
    )


html(f"<style>{Path('gaya.css').read_text(encoding='utf-8')}</style>")
html(
    '<div class="nav"><div class="logo">FrameFit</div>'
    '<div class="ket">Virtual try-on dan rekomendasi bingkai kacamata</div></div>'
)


# =================== model, katalog, kamera ===================
@st.cache_resource
def muat():
    # katalog: nama file "gaya-nomor.png"
    katalog = {}
    for f in sorted(Path("bingkai").glob("*.png")):
        katalog[f.stem] = {
            "gaya": f.stem.rsplit("-", 1)[0],
            "gambar": siapkan_bingkai(Image.open(f).convert("RGBA")),
        }
    return buat_detektor(), joblib.load("model.joblib"), katalog


@st.cache_resource
def buka_kamera():
    return cv2.VideoCapture(0)  # disimpan supaya webcam tidak dibuka ulang terus


def tutup_kamera():
    if st.session_state.get("kamera_terbuka"):
        buka_kamera().release()
        buka_kamera.clear()
        st.session_state.kamera_terbuka = False


def buka_gambar(data, mode):
    gambar = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert(mode)
    gambar.thumbnail((1280, 1280))
    return gambar


def skor_cocok(gaya, peluang):
    """Sangat cocok = 100, cukup = 60, lainnya = 20, dikalikan peluang tiap bentuk wajah."""
    total = 0
    for wajah, p in peluang.items():
        sangat, cukup = ATURAN[wajah]
        total += p * (100 if gaya in sangat else 60 if gaya in cukup else 20)
    return round(total)


def pilih(nama):
    st.session_state.pilihan = nama
    st.session_state.dipilih_sendiri = True


def ulang_kamera():
    """Buang foto lama supaya kamera menyala lagi."""
    st.session_state.pop("jepretan", None)
    st.session_state.pop("frame", None)


def ambil_jepretan():
    if st.session_state.get("frame") is not None:
        st.session_state.jepretan = st.session_state.frame


detektor, paket, katalog_dasar = muat()
katalog = dict(katalog_dasar)

# nilai slider dibaca lebih dulu, slidernya digambar di bawah foto
skala = st.session_state.get("skala", 1.0)
geser = st.session_state.get("geser", 0.02)

# =================== isian: foto dan bingkai (kanan) ===================
kiri, kanan = st.columns([1.1, 1], gap="large")
with kanan:
    ada_foto = any(
        st.session_state.get(k) is not None
        for k in ("foto_unggah", "foto_jepret", "jepretan")
    )
    panel = st.expander("Foto dan bingkai kacamata", expanded=not ada_foto)

with panel:
    with st.container(border=True, key="kartu_foto"):
        kepala_kartu("Foto wajah", "Tampak depan, cahaya merata, tanpa kacamata")
        sumber = st.radio(
            "Sumber foto",
            ["Unggah", "Kamera (jepret)", "Kamera langsung"],
            key="sumber",
            horizontal=True,
            label_visibility="collapsed",
            on_change=ulang_kamera,
        )
        berkas = None
        if sumber == "Unggah":
            berkas = st.file_uploader(
                "Foto wajah",
                type=["jpg", "jpeg", "png", "webp"],
                key="foto_unggah",
                label_visibility="collapsed",
            )
        elif sumber == "Kamera (jepret)":
            berkas = st.camera_input(
                "Ambil foto", key="foto_jepret", label_visibility="collapsed"
            )
        else:
            st.caption(
                "Kamera menyala otomatis. Hadapkan wajah, lalu klik Analisis wajah."
            )

    with st.container(border=True, key="kartu_kaca"):
        kepala_kartu(
            "Bingkai dari e-commerce",
            "Opsional, untuk mencoba kacamata dari foto produk",
        )
        berkas_kaca = st.file_uploader(
            "Foto produk",
            type=["jpg", "jpeg", "png", "webp"],
            key="kaca",
            label_visibility="collapsed",
        )
        if berkas_kaca is None:
            st.session_state.unggahan_lama = None
            st.caption(
                "Pakai foto produk tampak depan, berlatar putih, tidak dipakai model."
            )
        else:
            batas = st.slider("Penghapus latar putih", 180, 254, 235)
            gaya = st.selectbox(
                "Gaya bingkai",
                list(NAMA_GAYA),
                index=None,
                placeholder="Pilih sesuai bentuk lensa",
                format_func=NAMA_GAYA.get,
            )
            potongan = siapkan_bingkai(
                buka_gambar(berkas_kaca.getvalue(), "RGBA"), batas
            )
            if potongan is None:
                st.error("Gambar jadi kosong. Naikkan nilai penghapus latar.")
            else:
                tampilkan(potongan, lebar_maks=400)
                if gaya is None:
                    st.info("Pilih gaya bingkai supaya kecocokannya bisa dihitung.")
                else:
                    katalog = {
                        "unggahan": {"gaya": gaya, "gambar": potongan},
                        **katalog,
                    }
                    if st.session_state.get("unggahan_lama") != berkas_kaca.name:
                        st.session_state.unggahan_lama = berkas_kaca.name
                        pilih("unggahan")  # langsung dicoba

if st.session_state.get("pilihan") not in katalog:
    st.session_state.pilihan = next(iter(katalog))


# =================== bagian yang dipakai berulang ===================
def kontrol_bingkai():
    with st.container(border=True, key="kartu_atur"):
        kepala_kartu("Penyesuaian bingkai", "Geser kalau bingkai kurang pas")
        a, b = st.columns(2, gap="medium")
        a.slider("Ukuran bingkai", 0.70, 1.40, 1.00, 0.01, key="skala")
        b.slider("Posisi vertikal", -0.20, 0.20, 0.02, 0.01, key="geser")


def pemilih_bingkai(peluang=None):
    html(
        '<div class="judul-seksi"><h3>Pilih bingkai</h3>'
        "<span>Klik salah satu untuk langsung mencobanya</span></div>"
    )
    gaya_ada = sorted({x["gaya"] for x in katalog.values()})
    saring = st.radio(
        "Gaya",
        ["semua"] + gaya_ada,
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda g: "Semua" if g == "semua" else NAMA_GAYA[g],
    )
    with st.container(height=480, border=True, key="kartu_grid"):
        grid = st.container(key="grid_bingkai")
        for nama, data in katalog.items():
            if saring not in ("semua", data["gaya"]):
                continue
            with grid.container(key=f"item_{nama}"):
                tampilkan(data["gambar"], lebar_maks=300)
                teks = NAMA_GAYA[data["gaya"]]
                if peluang:
                    teks += f" (skor {skor_cocok(data['gaya'], peluang)})"
                st.caption(teks)
                st.button(
                    nama,
                    key=f"p_{nama}",
                    on_click=pilih,
                    args=(nama,),
                    width="stretch",
                    type="primary" if nama == st.session_state.pilihan else "secondary",
                )


# =================== ambil gambar (kiri) ===================
kamera_menyala = (
    sumber == "Kamera langsung" and st.session_state.get("jepretan") is None
)
if not kamera_menyala or PAKAI_WEBRTC:
    tutup_kamera()

foto = None
if sumber == "Kamera langsung":
    if kamera_menyala:
        bingkai = katalog[st.session_state.pilihan]["gambar"]
        with kanan:
            kartu(
                '<h4>Kamera langsung</h4><p class="muted">Izinkan akses kamera, hadapkan wajah '
                'lurus, lalu klik "Analisis wajah".</p>'
            )

        if PAKAI_WEBRTC:  # tekan START untuk menyalakan
            with kiri:
                ctx = webrtc_streamer(
                    key="tryon-live",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=PemrosesKamera,
                    media_stream_constraints={
                        "video": {
                            "width": {"ideal": 640},
                            "height": {"ideal": 480},
                            "frameRate": {"ideal": 20, "max": 24},
                        },
                        "audio": False,
                    },
                    rtc_configuration={
                        "iceServers": [
                            {"urls": ["stun:stun.l.google.com:19302"]},
                            {"urls": ["stun:stun1.l.google.com:19302"]},
                            {"urls": ["stun:stun.cloudflare.com:3478"]},
                        ]
                    },
                    async_processing=True,
                )
                pemroses = ctx.video_processor  # kosong sebelum START
                if pemroses:
                    pemroses.bingkai, pemroses.skala, pemroses.geser = (
                        bingkai,
                        skala,
                        geser,
                    )
                if st.button("Analisis wajah", type="primary", width="stretch"):
                    if pemroses and pemroses.foto_terakhir is not None:
                        st.session_state.jepretan = pemroses.foto_terakhir
                        st.rerun()
                    st.warning("Belum ada gambar. Tekan START dan tunggu video muncul.")
                kontrol_bingkai()
            pemilih_bingkai()
            st.stop()

        # cadangan: OpenCV, membuka webcam komputer ini
        with kiri:
            layar = st.empty()
            st.button(
                "Analisis wajah",
                type="primary",
                width="stretch",
                on_click=ambil_jepretan,
            )
            kontrol_bingkai()
        pemilih_bingkai()
        kamera = buka_kamera()
        st.session_state.kamera_terbuka = True
        while True:  # berhenti sendiri saat ada tombol atau slider yang dipakai
            berhasil, gambar = kamera.read()
            if not berhasil:
                layar.error("Kamera tidak bisa dibuka.")
                tutup_kamera()
                break
            # dicerminkan, lalu urutan warna BGR diubah ke RGB
            frame = cv2.cvtColor(cv2.flip(gambar, 1), cv2.COLOR_BGR2RGB)
            st.session_state.frame = frame
            titik = cari_titik_wajah(detektor, frame)
            if titik is not None:
                frame = pasang_kacamata(frame, titik, bingkai, skala, geser)
            tampilkan(frame, layar, 640)
        st.stop()
    foto = st.session_state.jepretan
    with kiri:
        st.button("Ambil ulang dari kamera", on_click=ulang_kamera)
elif berkas:
    foto = np.array(buka_gambar(berkas.getvalue(), "RGB"))

if foto is None:
    with kiri:
        with st.container(key="kosong"):
            html(
                '<div class="kosong"><b>Belum ada foto</b><span>Unggah foto wajah tampak depan '
                "untuk mencoba bingkai dan melihat skor kecocokannya.</span></div>"
            )
    pemilih_bingkai()
    st.stop()

# =================== analisis wajah ===================
mulai = time.perf_counter()
titik = cari_titik_wajah(detektor, foto)
waktu_deteksi = time.perf_counter() - mulai
if titik is None:
    with kiri:
        st.error("Wajah tidak terdeteksi. Gunakan foto tampak depan yang cukup terang.")
        tampilkan(foto)
    st.stop()

mulai = time.perf_counter()
fitur = pd.DataFrame([hitung_fitur(titik)])[paket["fitur"]]
model = paket["model"]
peluang = dict(zip(model.classes_, model.predict_proba(fitur)[0]))
bentuk = max(peluang, key=peluang.get)
waktu_model = time.perf_counter() - mulai

# selama pengguna belum memilih sendiri, pakai bingkai dengan skor tertinggi
if not st.session_state.get("dipilih_sendiri"):
    st.session_state.pilihan = max(
        katalog, key=lambda n: skor_cocok(katalog[n]["gaya"], peluang)
    )

terpilih = katalog[st.session_state.pilihan]
mulai = time.perf_counter()
hasil = pasang_kacamata(foto, titik, terpilih["gambar"], skala, geser)
waktu_tempel = time.perf_counter() - mulai

# =================== tampilan hasil ===================
with kiri:
    tampilkan(hasil, lebar_maks=1280)
    berkas_hasil = io.BytesIO()
    Image.fromarray(hasil).save(berkas_hasil, "PNG")
    st.download_button("Unduh hasil", berkas_hasil.getvalue(), "tryon.png", "image/png")
    kontrol_bingkai()

with kanan:
    tab1, tab2, tab3 = st.tabs(["Evaluasi", "Alternatif", "Teknis"])
    with tab1:
        skor = skor_cocok(terpilih["gaya"], peluang)
        status = "baik" if skor >= 75 else "sedang" if skor >= 55 else "buruk"
        kategori = {
            "baik": "Sangat Cocok",
            "sedang": "Cukup Cocok",
            "buruk": "Kurang Cocok",
        }[status]
        kartu(
            f'<div class="skor"><b>{skor}</b><small>dari 100</small></div>'
            f'<div><span class="badge" style="--c:{WARNA[status]}">{kategori}</span>'
            f"<h3>{st.session_state.pilihan}</h3>"
            f'<p class="muted">Gaya {NAMA_GAYA[terpilih["gaya"]]}</p></div>',
            "hasil",
        )
        isi = "".join(batang(NAMA_WAJAH[w], p) for w, p in peluang.items())
        kartu(f"<h4>Bentuk wajah: {NAMA_WAJAH[bentuk]}</h4>{isi}")

        sangat, cukup = ATURAN[bentuk]
        tingkat = (
            "baik"
            if terpilih["gaya"] in sangat
            else "sedang" if terpilih["gaya"] in cukup else "buruk"
        )
        miring = abs(math.degrees(kemiringan_mata(titik)))
        alasan = [
            (
                "baik" if peluang[bentuk] >= 0.7 else "sedang",
                f"Model menilai wajahmu {NAMA_WAJAH[bentuk].lower()} ({peluang[bentuk]:.0%} suara tetangga).",
            ),
            (
                tingkat,
                f"Gaya yang disarankan: {', '.join(NAMA_GAYA[g] for g in sangat)}.",
            ),
            ("baik" if miring < 10 else "sedang", f"Kemiringan kepala {miring:.0f}°."),
        ]
        baris = "".join(
            f'<div class="alasan"><b style="background:{WARNA[t]}">{IKON[t]}</b>'
            f"<span>{teks}</span></div>"
            for t, teks in alasan
        )
        kartu(f"<h4>Alasan</h4>{baris}")

    with tab2:
        st.caption("Bingkai lain dengan skor tertinggi untuk wajahmu.")
        lain = [n for n in katalog if n != st.session_state.pilihan]
        lain.sort(key=lambda n: skor_cocok(katalog[n]["gaya"], peluang), reverse=True)
        for nama in lain[:3]:
            with st.container(border=True, key=f"kartu_alt_{nama}"):
                a, b = st.columns([1, 1.4], vertical_alignment="center")
                tampilkan(katalog[nama]["gambar"], a, 300)
                b.markdown(
                    f"**{nama}** · skor {skor_cocok(katalog[nama]['gaya'], peluang)}"
                )
                b.button(
                    "Coba bingkai ini", key=f"a_{nama}", on_click=pilih, args=(nama,)
                )

    with tab3:
        a, b = st.columns(2)
        a.metric("Deteksi wajah", f"{waktu_deteksi * 1000:.0f} ms")
        b.metric("Fitur + klasifikasi", f"{waktu_model * 1000:.0f} ms")
        a.metric("Tempel bingkai", f"{waktu_tempel * 1000:.0f} ms")
        b.metric(
            "Total", f"{(waktu_deteksi + waktu_model + waktu_tempel) * 1000:.0f} ms"
        )
        kartu(
            f'<h4>Informasi model</h4><p class="muted">LDA + KNN (K={model[-1].n_neighbors}), '
            f'{len(paket["fitur"])} fitur<br>Ukuran foto {foto.shape[1]} × {foto.shape[0]} px</p>'
        )

pemilih_bingkai(peluang)
html(
    '<div class="jejak">Rekomendasi berdasarkan bentuk wajah, bukan pengganti saran optisi.</div>'
)
