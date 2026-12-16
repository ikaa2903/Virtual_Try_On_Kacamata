# Kamera langsung lewat browser (WebRTC). Dipakai saat aplikasi di-hosting di cloud.
import av
import numpy as np
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from fungsi import buat_detektor, cari_titik_wajah, pasang_kacamata


class PemrosesKamera(VideoProcessorBase):
    def __init__(self):
        self.detektor = buat_detektor()
        self.bingkai = None          # diisi dari app.py
        self.skala, self.geser = 1.0, 0.02
        self.foto_terakhir = None    # dipakai tombol "Analisis wajah"

    def recv(self, frame):
        # dicerminkan supaya terasa seperti bercermin
        foto = np.ascontiguousarray(frame.to_ndarray(format="rgb24")[:, ::-1])
        self.foto_terakhir = foto
        titik = cari_titik_wajah(self.detektor, foto)
        if titik is not None and self.bingkai is not None:
            foto = pasang_kacamata(foto, titik, self.bingkai, self.skala, self.geser)
        return av.VideoFrame.from_ndarray(foto, format="rgb24")
