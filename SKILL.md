---
name: receipt-extractor
description: Extract, validate, and export structured financial data (vendor, date, subtotal, tax, total) from receipt images (JPG, PNG) and multi-page PDF invoices using OpenCV, Tesseract OCR, and Pydantic.
---

# Receipt & Invoice Data Extractor Skill

Use this skill whenever the user asks to parse, extract, digitize, or verify financial fields from receipt photos or PDF invoices.

## Prerequisites
Ensure system Tesseract OCR and Python dependencies are installed in the workspace:
```bash
pip install -r requirements.txt
```
*(Requires `tesseract-ocr` installed on the host OS.)*

## Usage

### 1. Offline Mode (Zero API Key Required)
Run spatial Regex + heuristic extraction locally:
```bash
python cli.py path/to/receipt_or_invoice.pdf --mode regex
```

### 2. Hybrid LLM Mode (Complex Multi-Tax / GST Invoices)
If `GEMINI_API_KEY` is configured in the environment, use Gemini structured outputs for higher layout accuracy:
```bash
python cli.py path/to/receipt_or_invoice.pdf --mode llm
```

## Output Schema
The CLI prints clean JSON to stdout:
```json
{
  "vendor_name": "CARATLANE",
  "date": "2026-07-13",
  "subtotal": 39284.0,
  "tax": 1178.0,
  "total_amount": 40462.0,
  "pages_processed": 1,
  "avg_ocr_confidence": 0.88,
  "validation_warnings": []
}
```

## Guardrail Handling
Always inspect the `validation_warnings` array in the JSON output. If warnings are present (such as low OCR confidence or `Subtotal + Tax != Total`), surface them to the user and ask them to confirm the flagged numbers before saving to a database or spreadsheet.
