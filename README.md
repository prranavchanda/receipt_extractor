# 🧾 Automated Receipt & Invoice Data Extractor

An end-to-end Document AI pipeline that extracts, validates, and exports structured financial data from noisy receipt and GST invoice images.

🔗 **Live Demo:** [receiptextractor-mjhpgnzbb6dm2lx8n3ljok.streamlit.app](https://streamlit.app)

## 🏗️ System Architecture
`Raw Image` ➔ `OpenCV Preprocessing (Resize, Denoise, Adaptive Threshold)` ➔ `Tesseract OCR (Bounding Boxes & Confidence)` ➔ `Dual Extraction (Offline Spatial Regex OR Gemini 3.5 Flash Lite + Pydantic)` ➔ `Validation Guardrails (Math & Confidence Checks)` ➔ `HITL Editable UI & CSV/JSON Export`

## 🚀 Key Features
- **OpenCV Image Cleanup:** Removes uneven shadows and camera noise using Gaussian blur and adaptive thresholding.
- **Confidence-Aware Bounding Boxes:** Color-codes OCR detections (Green `>= 0.75`, Red `< 0.75`) to visually highlight uncertain fields.
- **Dual Parsing Modes:**
  - *Offline Regex + Spatial Heuristics:* Zero-cost local extraction sorted by vertical `y_position`.
  - *Hybrid OCR + Gemini 3.5 Flash Lite:* Enforces strict Pydantic JSON schemas for complex multi-tax GST invoices.
- **Automated Validation Guardrails:** Flags low-confidence OCR scans and verifies accounting consistency (`Subtotal + Tax = Total`).

## 🛠️ Tech Stack
- **Computer Vision & OCR:** OpenCV, Tesseract OCR (`pytesseract`)
- **Extraction & Validation:** Pydantic, Google GenAI SDK (`gemini-3.5-flash-lite`), Regex
- **Frontend & Deployment:** Streamlit, Pandas, Streamlit Community Cloud
