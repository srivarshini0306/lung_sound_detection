import streamlit as st
import librosa
import librosa.display
import os
import tempfile
import warnings
import tensorflow as tf
import matplotlib.pyplot as plt

from classification import load_model, LungSoundClassifier
from signal_processing import LungSoundAnalyzer
from utils import pretty_print_analysis, export_json

# ---------------------------
# Suppress TF / warnings
# ---------------------------
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

# ---------------------------
# CLASS LABELS
# ---------------------------
CLASSES = ["COPD", "Bronchiolitis", "Pneumonia", "URTI", "Healthy"]

# ---------------------------
# Classification
# ---------------------------
def run_classification(y, sr):
    """
    Run GRU-based lung disease classification.
    """
    st.subheader("🔎 Classification (Deep Learning)")

    model = load_model()
    classifier = LungSoundClassifier(model)

    label, confidence, scores = classifier.predict(y, sr)

    st.write(f"**Predicted Disease:** {label}")
    st.write(f"**Confidence:** {confidence*100:.2f}%")
    st.write("**Raw Scores:**", scores.tolist())

    st.subheader("Waveform of Input Sound")
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Waveform")
    st.pyplot(fig)

# ---------------------------
# Signal Processing
# ---------------------------
def run_signal_processing(uploaded_file):
    """
    Run lung signal processing analysis.
    """
    st.subheader("📊 Signal Processing Analysis")

    # Save uploaded file to temp path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_wav_path = tmp.name

    analyzer = LungSoundAnalyzer(temp_wav_path)
    results = analyzer.analyze()

    # Pretty print to console
    pretty_print_analysis(results)

    # Show results in Streamlit
    st.json({k: v for k, v in results.items() if k != "_data"})

    # Export JSON
    os.makedirs("reports", exist_ok=True)
    export_json(results, "reports/lung_report.json")

    # Show plots
    analyzer.plot_all()

    os.remove(temp_wav_path)

# ---------------------------
# Main App
# ---------------------------
def main():
    st.set_page_config(page_title="Lung Sound Analysis App", layout="wide")

    st.title("🫁 Lung Sound Analysis App")
    st.write("Upload a lung sound `.wav` file to analyze using Deep Learning and Signal Processing.")

    uploaded_file = st.file_uploader("Upload lung sound audio (.wav)", type=["wav"])

    if uploaded_file is not None:
        # Load audio for classification
        y, sr = librosa.load(uploaded_file, sr=22050)

        # Tabs
        tab1, tab2 = st.tabs(["Classification", "Signal Processing"])

        with tab1:
            run_classification(y, sr)

        with tab2:
            run_signal_processing(uploaded_file)

# ---------------------------
# Entry Point
# ---------------------------
if __name__ == "__main__":
    main()
