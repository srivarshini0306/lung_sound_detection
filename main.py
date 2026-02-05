import streamlit as st
import librosa
import librosa.display
import os
import tempfile
import warnings
import tensorflow as tf
import matplotlib.pyplot as plt
import json
import numpy as np

from classification import load_model, LungSoundClassifier
from signal_processing import LungSoundAnalyzer
from report_generator.lung_report import generate_lung_report
from utils import export_json

# -----------------------------
# Environment & warnings
# -----------------------------
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

REPORT_PATH = "reports/lung_report.json"

# -----------------------------
# Classification
# -----------------------------
def run_classification(y, sr, results_dict):
    st.subheader("🔎 Classification (Deep Learning)")

    model = load_model()
    classifier = LungSoundClassifier(model)

    predicted_label, confidence, probs = classifier.predict(y, sr)

    st.write(f"**Predicted Disease:** {predicted_label}")
    st.write(f"**Confidence:** {confidence * 100:.2f}%")

    st.subheader("Waveform")
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Lung Sound Waveform")
    st.pyplot(fig)

    # Save classification result for report
    results_dict["classification"] = predicted_label
    results_dict["confidence"] = float(confidence)

    return results_dict

# -----------------------------
# Signal Processing
# -----------------------------
def run_signal_processing(uploaded_file, results_dict):
    st.subheader("📊 Signal Processing Analysis")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.getbuffer())
        wav_path = tmp.name

    analyzer = LungSoundAnalyzer(wav_path)
    sp_results = analyzer.analyze()

    # Merge results (DO NOT overwrite)
    results_dict.update(sp_results)

    # Save JSON safely (no numpy arrays)
    os.makedirs("reports", exist_ok=True)
    export_json(results_dict, REPORT_PATH)

    # Show numeric results
    st.json({k: v for k, v in results_dict.items() if k != "_data"})

    # Plots
    analyzer.plot_all()

    os.remove(wav_path)

# -----------------------------
# Agent Tab (UI ONLY)
# -----------------------------
def run_agent_tab():
    st.subheader("💬 Chat with Agent")
    st.info(
        "This section is reserved for future AI assistant integration.\n\n"
        "Currently, no agent logic is connected."
    )

# -----------------------------
# Main App
# -----------------------------
def main():
    st.set_page_config(page_title="🫁 Lung Sound Analysis App", layout="centered")

    st.title("🫁 Lung Sound Analysis App")
    st.write(
        "Upload a lung sound `.wav` file to analyze respiratory conditions using "
        "Deep Learning and Signal Processing."
    )

    uploaded_file = st.file_uploader("Upload lung sound (.wav)", type=["wav"])

    if uploaded_file is not None:
        y, sr = librosa.load(uploaded_file, sr=22050)
        results_dict = {}

        tab1, tab2, tab3, tab4 = st.tabs(
            ["Classification", "Signal Processing", "💬 Chat with Agent", "Final Report"]
        )

        with tab1:
            results_dict = run_classification(y, sr, results_dict)

        with tab2:
            run_signal_processing(uploaded_file, results_dict)

        with tab3:
            run_agent_tab()

        with tab4:
            st.header("📄 Lung Sound Report")
            generate_lung_report(REPORT_PATH, patient_info)

# -----------------------------
# Entry Point
# -----------------------------
if __name__ == "__main__":
    patient_info = {
        "name": "Demo Patient",
        "age": 45,
        "gender": "Female"
    }
    main()

