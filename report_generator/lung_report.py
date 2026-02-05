import json
from datetime import datetime
from io import BytesIO

import streamlit as st
from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import RGBColor


# -------------------------------------------------
# DOCX REPORT GENERATION
# -------------------------------------------------
def create_lung_docx_report(report: dict, patient_info: dict):
    doc = Document()

    # ---------------- Title ----------------
    title = doc.add_heading("Lung Sound Analysis Report", 0)
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    # ---------------- Patient Info ----------------
    doc.add_paragraph(
        f"Patient: {patient_info['name']} | "
        f"Age: {patient_info['age']} | "
        f"Gender: {patient_info['gender']}"
    ).bold = True

    doc.add_paragraph(
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    doc.add_paragraph("-" * 40)

    # ---------------- Classification ----------------
    doc.add_heading("Predicted Disease", level=1)
    pred = report.get("prediction", "Unknown")
    run = doc.add_paragraph(pred).runs[0]
    run.bold = True
    if pred.lower() != "healthy":
        run.font.color.rgb = RGBColor(255, 0, 0)

    # ---------------- Summary ----------------
    doc.add_heading("Summary", level=1)
    table = doc.add_table(rows=5, cols=2)
    table.style = "LightShading-Accent1"

    table.cell(0, 0).text = "Recording Duration (s)"
    table.cell(0, 1).text = f"{report.get('duration_s', 0):.2f}"

    table.cell(1, 0).text = "Breaths Detected"
    table.cell(1, 1).text = str(report.get("breaths_detected", "N/A"))

    br = report.get("breathing_rate")
    table.cell(2, 0).text = "Estimated Breathing Rate (breaths/min)"
    table.cell(2, 1).text = f"{br:.1f}" if br else "N/A"

    table.cell(3, 0).text = "Signal-to-Noise Ratio (dB)"
    table.cell(3, 1).text = f"{report.get('SNR_dB', 0):.2f}"

    table.cell(4, 0).text = "Sampling Frequency (Hz)"
    table.cell(4, 1).text = str(report.get("fs"))

    # ---------------- Spectral ----------------
    doc.add_heading("Spectral Energy Distribution", level=1)
    spec = report.get("spectral", {})

    spec_table = doc.add_table(rows=4, cols=2)
    spec_table.style = "LightShading-Accent2"

    spec_table.cell(0, 0).text = "Low Band Energy (50–400 Hz)"
    spec_table.cell(0, 1).text = f"{spec.get('low_band_energy_%', 0):.2f} %"

    spec_table.cell(1, 0).text = "Mid Band Energy (400–1600 Hz)"
    spec_table.cell(1, 1).text = f"{spec.get('mid_band_energy_%', 0):.2f} %"

    spec_table.cell(2, 0).text = "High Band Energy (1600–2500 Hz)"
    spec_table.cell(2, 1).text = f"{spec.get('high_band_energy_%', 0):.2f} %"

    spec_table.cell(3, 0).text = "Spectral Centroid (Hz)"
    spec_table.cell(3, 1).text = f"{spec.get('spectral_centroid_hz', 0):.2f}"

    # ---------------- Adventitious ----------------
    doc.add_heading("Adventitious Sound Indices", level=1)
    adv = report.get("adventitious", {})

    adv_table = doc.add_table(rows=2, cols=2)
    adv_table.style = "LightShading-Accent3"

    adv_table.cell(0, 0).text = "Wheeze Index (%)"
    adv_table.cell(0, 1).text = f"{adv.get('wheeze_index_%', 0):.2f}"

    adv_table.cell(1, 0).text = "Crackle Index (%)"
    adv_table.cell(1, 1).text = f"{adv.get('crackle_index_%', 0):.2f}"

    # ---------------- Impression ----------------
    doc.add_heading("Clinical Impression", level=1)
    if pred.lower() == "healthy":
        doc.add_paragraph(
            "Breathing sounds appear within normal limits. "
            "No dominant wheeze or crackle patterns detected."
        )
    else:
        doc.add_paragraph(
            "Abnormal respiratory patterns detected. "
            "Presence of adventitious sounds suggests possible pathology. "
            "Clinical correlation is recommended."
        )

    doc.add_paragraph(
        "Disclaimer: This report is generated using AI-based signal analysis "
        "and is intended for academic and research purposes only."
    )

    # ---------------- Save ----------------
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


# -------------------------------------------------
# STREAMLIT REPORT VIEW
# -------------------------------------------------
def generate_lung_report(report_path: str, patient_info: dict):
    with open(report_path, "r") as f:
        report = json.load(f)

    st.header("🫁 Lung Sound Analysis Report")

    st.markdown(
        f"**Patient:** {patient_info['name']} | "
        f"**Age:** {patient_info['age']} | "
        f"**Gender:** {patient_info['gender']}"
    )

    st.markdown(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.markdown("---")

    # ---------------- Prediction ----------------
    st.subheader("Predicted Disease")
    st.markdown(f"### 🩺 **{report.get('prediction', 'Unknown')}**")

    # ---------------- Summary ----------------
    st.subheader("Summary")
    st.markdown(
        f"- **Duration:** {report.get('duration_s', 0):.2f} s  \n"
        f"- **Breaths Detected:** {report.get('breaths_detected', 'N/A')}  \n"
        f"- **Breathing Rate:** "
        f"{report['breathing_rate']:.1f} breaths/min"
        if report.get("breathing_rate") else
        "- **Breathing Rate:** N/A"
    )

    st.markdown(f"- **SNR:** {report.get('SNR_dB', 0):.2f} dB")

    # ---------------- Spectral ----------------
    st.subheader("Spectral Analysis")
    st.json(report.get("spectral", {}))

    # ---------------- Adventitious ----------------
    st.subheader("Adventitious Sound Indices")
    st.json(report.get("adventitious", {}))

    # ---------------- Download ----------------
    st.download_button(
        "📄 Download Lung Report (DOCX)",
        data=create_lung_docx_report(report, patient_info),
        file_name="lung_sound_report.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


