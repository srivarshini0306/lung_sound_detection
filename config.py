import os

# -----------------------------
# Hugging Face Model Config
# -----------------------------
HF_REPO_ID = "srivarshini0306/body_sound_detection"
HF_MODEL_FILENAME = "lung_model.h5"

# -----------------------------
# Audio Config
# -----------------------------
SAMPLE_RATE = 22050
N_MFCC = 52

# -----------------------------
# Lung Disease Classes
# -----------------------------
CLASSES = [
    "COPD",
    "Bronchiolitis",
    "Pneumonia",
    "URTI",
    "Healthy"
]

# -----------------------------
# TensorFlow Optimization
# -----------------------------
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

