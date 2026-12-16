# LANGKAH 2: latih model LDA + KNN
import joblib
import matplotlib
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENTUK = ["heart", "oblong", "round"]

# ---------- baca data ----------
data = pd.read_csv("data/fitur_wajah.csv")
data = data[data["label"].isin(BENTUK)]
kolom_fitur = [k for k in data.columns if k.startswith(("r_", "sudut", "kx", "ky"))]

latih = data[data["split"] == "train"]
valid = data[data["split"] == "valid"]
uji = data[data["split"] == "test"]
print(f"Data latih {len(latih)}, validasi {len(valid)}, uji {len(uji)}")


def buat_model(k):
    return make_pipeline(
        StandardScaler(),                    # samakan skala semua angka
        LinearDiscriminantAnalysis(),        # ringkas fitur menjadi 2 angka
        KNeighborsClassifier(n_neighbors=k), # tebak dari k tetangga terdekat
    )


# ---------- cari nilai K terbaik memakai data validasi ----------
k_terbaik, akurasi_terbaik = 0, 0
for k in range(3, 62, 2):
    model = buat_model(k).fit(latih[kolom_fitur], latih["label"])
    akurasi = model.score(valid[kolom_fitur], valid["label"])
    if akurasi > akurasi_terbaik:
        k_terbaik, akurasi_terbaik = k, akurasi
print(f"K terbaik = {k_terbaik} (akurasi validasi {akurasi_terbaik:.1%})")

# ---------- uji sekali pada data uji ----------
model = buat_model(k_terbaik).fit(latih[kolom_fitur], latih["label"])
tebakan = model.predict(uji[kolom_fitur])
print(f"Akurasi data uji: {accuracy_score(uji['label'], tebakan):.1%}")
print(classification_report(uji["label"], tebakan, digits=3))

ConfusionMatrixDisplay.from_predictions(uji["label"], tebakan, cmap="Blues")
plt.title(f"Confusion Matrix LDA + KNN (K={k_terbaik})")
plt.savefig("hasil/confusion_matrix.png", dpi=150, bbox_inches="tight")

joblib.dump({"model": model, "fitur": kolom_fitur}, "model.joblib")
print("Model disimpan ke model.joblib")
