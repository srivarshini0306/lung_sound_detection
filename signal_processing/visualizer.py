import matplotlib.pyplot as plt
import streamlit as st
import numpy as np

def plot_results(data, fs):
    t = np.arange(len(data["raw"])) / fs

    fig, ax = plt.subplots(figsize=(14,4))
    ax.plot(t, data["raw"], alpha=0.3, label="raw")
    ax.plot(t, data["filtered"], label="filtered")
    ax.plot(
        t,
        data["envelope"] / np.max(data["envelope"]) * np.max(data["filtered"]),
        label="envelope (scaled)"
    )
    ax.scatter(
        data["peaks"] / fs,
        data["envelope"][data["peaks"]],
        color="red",
        marker="x",
        label="breaths"
    )
    ax.legend()
    ax.set_title("Lung Sound with Detected Breaths")
    st.pyplot(fig)

