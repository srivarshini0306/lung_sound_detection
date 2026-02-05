import tensorflow as tf
from tensorflow.keras.layers import GRU as OriginalGRU
from huggingface_hub import hf_hub_download
from config import HF_REPO_ID, HF_MODEL_FILENAME
import streamlit as st


# Custom GRU to handle 'time_major' argument
class CustomGRU(OriginalGRU):
    def __init__(self, *args, **kwargs):
        if "time_major" in kwargs:
            del kwargs["time_major"]
        super().__init__(*args, **kwargs)


@st.cache_resource
def load_model():
    """
    Load lung GRU model from Hugging Face with custom GRU fix.
    """
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_MODEL_FILENAME,
        repo_type="model"
    )

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"GRU": CustomGRU}
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
