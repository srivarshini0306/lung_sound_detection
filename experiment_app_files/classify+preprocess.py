import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
import tempfile
import json
import os

from tensorflow.keras.layers import GRU as OriginalGRU

from signal_processing.analyzer import LungSoundAnalyzer

# -------------------------
# Custom GRU
# -------------------------
class CustomGRU(OriginalGRU):
    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "lung_model.h5",
        custom_objects={"GRU": CustomGRU}
    )

model = load_model()

CLASSES = ["COPD", "Bronchiolitis", "Pneumonia", "URTI", "Healthy"]

st.set_page_config(page_title="Lung Sound Analyzer (Experiment)", layout="wide")
st.title("🫁 Lung Sound Analyzer – Experimental")

uploaded_file = st.file_uploader("Upload lung sound (.wav)", type=["wav"])

tab1, tab2 = st.tabs(["Classification", "Signal Processing"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # ---------------- CLASSIFICATION ----------------
    with tab1:
        st.header("🔎 Classification (GRU)")

        y, sr = librosa.load(tmp_path, sr=22050)
        librosa.display.waveshow(y, sr=sr)
        st.pyplot(plt.gcf())

        y = librosa.effects.time_stretch(y, rate=1.2)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=52)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        X = mfcc_mean.reshape(1, 1, 52)

        preds = np.squeeze(model.predict(X))
        cls = np.argmax(preds)

        st.success(f"Predicted Disease: **{CLASSES[cls]}**")
        st.bar_chart({CLASSES[i]: preds[i] for i in range(len(CLASSES))})

    # ---------------- SIGNAL PROCESSING ----------------
    with tab2:
        st.header("📊 Signal Processing")

        analyzer = LungSoundAnalyzer(tmp_path)
        results = analyzer.analyze()

        st.json({k: v for k, v in results.items() if k != "_data"})
        analyzer.plot_all()

        os.makedirs("reports", exist_ok=True)
        report_path = "reports/lung_experiment_report.json"
        with open(report_path, "w") as f:
            json.dump({k: v for k, v in results.items() if k != "_data"}, f, indent=4)

        st.download_button(
            "Download Report (JSON)",
            data=json.dumps(results, indent=2),
            file_name="lung_experiment_report.json",
            mime="application/json"
        )

    os.remove(tmp_path)

else:
    st.info("Upload a lung sound file to begin.")
