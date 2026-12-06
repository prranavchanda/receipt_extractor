import json
import os
import pandas as pd
import streamlit as st
from src.preprocess import preprocess_receipt
from src.ocr_engine import run_ocr
from src.extractor import extract_with_regex, extract_with_llm
from src.validator import validate_receipt

st.set_page_config(page_title="Receipt Data Extractor", layout="wide")
st.title("🧾 Automated Receipt & Invoice Extractor")
st.write("Upload a receipt or GST invoice to extract, validate, and export structured financial data.")

# Load default key from Streamlit Secrets or environment if available
default_api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Extraction Engine")
    mode = st.radio(
        "Choose Parsing Mode:",
        ["Hybrid OCR + Gemini 3.5 Flash Lite", "Offline Regex + Spatial Heuristics"],
    )
    user_api_key = ""
    if mode == "Hybrid OCR + Gemini 3.5 Flash Lite":
        if default_api_key:
            st.success("🔑 Built-in demo API key loaded")
            user_api_key = st.text_input("Or override with your Gemini API Key:", type="password")
        else:
            user_api_key = st.text_input("Gemini API Key", type="password", help="Get a free key from Google AI Studio")

active_api_key = user_api_key.strip() or default_api_key

uploaded_file = st.file_uploader("Upload Receipt or Invoice (JPG, PNG, PDF)", type=["jpg", "jpeg", "png", "pdf"])

if uploaded_file is not None:
    image_bytes = uploaded_file.read()

    with st.spinner("Running OpenCV preprocessing, OCR, and field extraction..."):
        original, cleaned = preprocess_receipt(image_bytes, uploaded_file.name)
        items, annotated_img = run_ocr(original, cleaned)

        if mode == "Hybrid OCR + Gemini 3.5 Flash Lite" and active_api_key:
            try:
                structured_data = extract_with_llm(items, active_api_key)
            except Exception as e:
                st.error(f"LLM Error: {e}. Falling back to Regex mode.")
                structured_data = extract_with_regex(items)
        else:
            if mode == "Hybrid OCR + Gemini 3.5 Flash Lite" and not active_api_key:
                st.info("Enter a Gemini API Key in the sidebar to use LLM mode. Running Offline Regex mode.")
            structured_data = extract_with_regex(items)

        warnings = validate_receipt(structured_data, items)

    if warnings:
        st.warning("⚠️ **Human Review Recommended:**\n" + "\n".join(f"- {w}" for w in warnings))
    else:
        st.success("✅ **All Validation Checks Passed** (High OCR confidence & consistent fields)")

    col1, col2, col3 = st.columns([1, 1, 1.2])

    with col1:
        st.subheader("1. Preprocessed (OpenCV)")
        st.image(cleaned, use_column_width=True)

    with col2:
        st.subheader("2. OCR Bounding Boxes")
        st.caption("Green = High Confidence | Red = Flagged (< 0.75)")
        st.image(annotated_img, use_column_width=True)

    with col3:
        st.subheader("3. Extracted & Editable Data")
        st.caption(f"Average OCR Confidence: **{structured_data.avg_confidence:.1%}**")

        vendor = st.text_input("Vendor Name", value=structured_data.vendor_name)
        date_val = st.text_input("Date", value=structured_data.date or "")
        
        c1, c2, c3 = st.columns(3)
        subtotal = c1.number_input("Subtotal", value=float(structured_data.subtotal or 0.0), step=0.01)
        tax = c2.number_input("Tax", value=float(structured_data.tax or 0.0), step=0.01)
        total = c3.number_input("Total Amount", value=float(structured_data.total_amount or 0.0), step=0.01)

        final_record = {
            "vendor_name": vendor,
            "date": date_val,
            "subtotal": subtotal,
            "tax": tax,
            "total_amount": total,
            "avg_ocr_confidence": structured_data.avg_confidence,
        }

        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            label="📥 Download JSON",
            data=json.dumps(final_record, indent=2),
            file_name="receipt_data.json",
            mime="application/json",
            use_container_width=True,
        )

        csv_data = pd.DataFrame([final_record]).to_csv(index=False)
        dl_col2.download_button(
            label="📥 Download CSV",
            data=csv_data,
            file_name="receipt_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("View Raw OCR Detections"):
            if items:
                st.dataframe(pd.DataFrame(items)[["text", "confidence"]], use_container_width=True)
