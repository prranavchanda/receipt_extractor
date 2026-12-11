import argparse
import json
import os
import sys

from src.preprocess import preprocess_receipt, get_pdf_page_count
from src.ocr_engine import run_ocr
from src.extractor import extract_with_regex, extract_with_llm
from src.validator import validate_receipt

def main():
    parser = argparse.ArgumentParser(
        description="Extract structured financial data from receipt images or multi-page PDFs."
    )
    parser.add_argument("file_path", help="Path to receipt or invoice (JPG, PNG, PDF)")
    parser.add_argument(
        "--mode",
        choices=["regex", "llm"],
        default="regex",
        help="Extraction mode: 'regex' (offline) or 'llm' (requires GEMINI_API_KEY env var)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(json.dumps({"error": f"File not found: {args.file_path}"}))
        sys.exit(1)

    with open(args.file_path, "rb") as f:
        file_bytes = f.read()

    filename = os.path.basename(args.file_path)
    is_pdf = filename.lower().endswith(".pdf")
    total_pages = get_pdf_page_count(file_bytes) if is_pdf else 1

    all_items = []
    y_offset = 0

    for page_idx in range(total_pages):
        original, cleaned = preprocess_receipt(file_bytes, filename, page_num=page_idx)
        page_items, _ = run_ocr(original, cleaned)
        for item in page_items:
            item["y_position"] += y_offset
            item["page"] = page_idx + 1
        all_items.extend(page_items)
        y_offset += original.shape[0]

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if args.mode == "llm" and api_key:
        structured_data = extract_with_llm(all_items, api_key)
    else:
        structured_data = extract_with_regex(all_items)

    warnings = validate_receipt(structured_data, all_items)

    output = {
        "vendor_name": structured_data.vendor_name,
        "date": structured_data.date,
        "subtotal": structured_data.subtotal,
        "tax": structured_data.tax,
        "total_amount": structured_data.total_amount,
        "pages_processed": total_pages,
        "avg_ocr_confidence": structured_data.avg_confidence,
        "validation_warnings": warnings,
    }

    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    main()
