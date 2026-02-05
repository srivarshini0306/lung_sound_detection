import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import GRU as OriginalGRU

# -------------------------
# Custom GRU (time_major fix)
# -------------------------
class CustomGRU(OriginalGRU):
    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)

# -------------------------
# Load Lung Model
# -------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "lung_model.h5",
        custom_objects={"GRU": CustomGRU}
    )
    return model

model = load_model()

CLASSES = ["COPD", "Bronchiolitis", "Pneumonia", "URTI", "Healthy"]

st.set_page_config(page_title="Lung Disease Classification (Experiment)")
st.title("🫁 Lung Disease Classification – Experimental App")

uploaded_file = st.file_uploader("Upload lung sound (.wav)", type=["wav"])

if uploaded_file is not None:
    y, sr = librosa.load(uploaded_file, sr=22050)

    st.subheader("Waveform")
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    st.pyplot(fig)

    # MFCC extraction (same as training)
    y = librosa.effects.time_stretch(y, rate=1.2)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=52)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    X = mfcc_mean.reshape(1, 1, 52)

    preds = model.predict(X)
    preds = np.squeeze(preds)

    cls = np.argmax(preds)
    confidence = preds[cls]

    st.subheader("🔮 Prediction")
    st.success(f"Disease: **{CLASSES[cls]}**")
    st.info(f"Confidence: **{confidence*100:.2f}%**")

    st.subheader("Class Probabilities")
    st.bar_chart({CLASSES[i]: preds[i] for i in range(len(CLASSES))})
