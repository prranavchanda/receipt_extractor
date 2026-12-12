import json
import os
import cv2
import pandas as pd
import streamlit as st
from src.preprocess import preprocess_receipt, get_pdf_page_count, extract_native_pdf_text
from src.ocr_engine import run_ocr
from src.extractor import extract_structured_data, ReceiptData
from src.validator import validate_receipt

st.set_page_config(page_title="Receipt Data Extractor", layout="wide")
st.title("🧾 Automated Receipt & Invoice Extractor")
st.write("Upload a receipt or multi-page GST invoice (JPG, PNG, PDF) to extract, validate, and export structured data.")

@st.cache_data(show_spinner=False)
def cached_ocr_pipeline(
    file_bytes: bytes,
    filename: str,
    total_pages: int,
    selected_page: int,
    process_all: bool,
    force_ocr_on_pdf: bool,
):
    cleaned_preview, annotated_preview = None, None
    all_items = []
    cleaned_pages = []
    native_texts = []

    is_pdf = filename.lower().endswith(".pdf")
    pages_to_run = range(total_pages) if (is_pdf and process_all) else [selected_page - 1]
    y_offset = 0

    for page_idx in pages_to_run:
        original, cleaned = preprocess_receipt(file_bytes, filename, page_num=page_idx)
        cleaned_pages.append(cleaned)

        page_native_text = extract_native_pdf_text(file_bytes, page_num=page_idx) if is_pdf else ""
        if page_native_text:
            native_texts.append(page_native_text)

        # Only run slow Tesseract OCR on photos, scanned PDFs, or if explicitly requested
        needs_ocr = (not is_pdf) or (len(page_native_text.strip()) < 40) or force_ocr_on_pdf

        if needs_ocr:
            page_items, annotated_img = run_ocr(original, cleaned)
            for item in page_items:
                item["y_position"] += y_offset
                item["page"] = page_idx + 1
            all_items.extend(page_items)
        else:
            annotated_img = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        y_offset += original.shape[0]

        if page_idx == (selected_page - 1):
            cleaned_preview = cleaned
            annotated_preview = annotated_img

    if cleaned_preview is None:
        orig_p, cleaned_preview = preprocess_receipt(file_bytes, filename, page_num=selected_page - 1)
        annotated_preview = cv2.cvtColor(orig_p, cv2.COLOR_BGR2RGB)

    combined_native_text = "\n".join(native_texts)
    return all_items, cleaned_preview, annotated_preview, cleaned_pages, combined_native_text

default_api_key = os.getenv("GEMINI_API_KEY", "")
if not default_api_key:
    try:
        default_api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_api_key = ""

with st.sidebar:
    st.header("⚙️ Extraction Engine")
    selected_model = st.selectbox(
        "Select Vision LLM (Free Tier):",
        options=["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        index=0,
        help="gemini-3.5-flash-lite: Fastest & highest free rate limit. gemini-4-hydrogen: Latest Gemini 4 multimodal model.",
    )
    force_ocr_pdf = st.checkbox(
        "Draw OCR boxes on digital PDFs",
        value=False,
        help="Off by default for ~1.5s extraction on digital PDFs; turn on to run Tesseract bounding boxes.",
    )
    st.caption("Pipeline: OpenCV + PyMuPDF/Tesseract + Pydantic")

    if default_api_key:
        st.success("🔑 Built-in demo API key active")
        user_api_key = st.text_input("Or override with your Gemini API Key:", type="password")
    else:
        user_api_key = st.text_input("Gemini API Key", type="password", help="Get a free key from Google AI Studio")

active_api_key = user_api_key.strip() or default_api_key

uploaded_file = st.file_uploader(
    "Upload Receipt or Invoice (JPG, PNG, PDF)", type=["jpg", "jpeg", "png", "pdf"]
)

if uploaded_file is not None:
    if not active_api_key:
        st.error("Please enter a Gemini API Key in the sidebar to run extraction.")
        st.stop()

    file_bytes = uploaded_file.read()
    is_pdf = uploaded_file.name.lower().endswith(".pdf")
    total_pages = get_pdf_page_count(file_bytes) if is_pdf else 1

    selected_page = 1
    process_all_pages = False

    if is_pdf and total_pages > 1:
        st.info(f"📄 **Multi-page PDF detected ({total_pages} pages)**")
        p_col1, p_col2 = st.columns([1, 2])
        with p_col1:
            selected_page = st.number_input(
                "Preview / Extract Page", min_value=1, max_value=total_pages, value=1, step=1
            )
        with p_col2:
            st.write("")
            st.write("")
            process_all_pages = st.checkbox(
                "Combine all pages for field extraction",
                value=True,
            )

    actual_model_used = selected_model

    with st.spinner(f"Extracting fields with {selected_model}..."):
        all_items, cleaned_preview, annotated_preview, cleaned_pages, combined_native_text = cached_ocr_pipeline(
            file_bytes, uploaded_file.name, total_pages, selected_page, process_all_pages, force_ocr_pdf
        )

        try:
            structured_data = extract_structured_data(
                all_items,
                active_api_key,
                model_name=selected_model,
                page_images=cleaned_pages,
                native_text=combined_native_text,
            )
        except Exception as e:
            if selected_model != "gemini-3.5-flash-lite":
                st.info(f"⚡ **{selected_model}** is temporarily busy on the free tier. Automatically failed over to **gemini-3.5-flash-lite**.")
                actual_model_used = "gemini-3.5-flash-lite"
                try:
                    structured_data = extract_structured_data(
                        all_items,
                        active_api_key,
                        model_name="gemini-3.5-flash-lite",
                        page_images=cleaned_pages,
                        native_text=combined_native_text,
                    )
                except Exception as fallback_err:
                    st.error(f"Extraction Error: {fallback_err}")
                    structured_data = ReceiptData()
            else:
                st.error(f"Extraction Error: {e}")
                structured_data = ReceiptData()

        warnings = validate_receipt(structured_data, all_items)

    if warnings:
        st.warning("⚠️ **Human Review Recommended:**\n" + "\n".join(f"- {w}" for w in warnings))
    else:
        st.success("✅ **All Validation Checks Passed** (High confidence & consistent fields)")

    col1, col2, col3 = st.columns([1, 1, 1.2])

    with col1:
        st.subheader(f"1. Preprocessed (Page {selected_page})")
        st.image(cleaned_preview, use_column_width=True)

    with col2:
        st.subheader(f"2. Visual Preview (Page {selected_page})")
        st.caption("Green = High Confidence | Red = Flagged (< 0.75)")
        st.image(annotated_preview, use_column_width=True)

    with col3:
        st.subheader("3. Extracted & Editable Data")
        scope_label = f"All {total_pages} pages combined" if (is_pdf and process_all_pages) else f"Page {selected_page}"
        st.caption(f"Model: **{actual_model_used}** | Scope: **{scope_label}** | Conf: **{structured_data.avg_confidence:.1%}**")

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
            "model_used": actual_model_used,
            "pages_processed": total_pages if (is_pdf and process_all_pages) else 1,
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

        with st.expander("View Raw Extracted Text / OCR"):
            if all_items:
                cols = ["page", "text", "confidence"] if is_pdf else ["text", "confidence"]
                st.dataframe(pd.DataFrame(all_items)[cols], use_container_width=True)
            elif combined_native_text:
                st.text(combined_native_text)
