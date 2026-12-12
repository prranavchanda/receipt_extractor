import re
from typing import Optional
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from google import genai

class ReceiptData(BaseModel):
    vendor_name: str = Field(default="Unknown Vendor", description="Main store, seller, or company name (not 'Tax Invoice')")
    date: Optional[str] = Field(default=None, description="Invoice or order date (e.g. 14.10.2026 or DD/MM/YYYY)")
    subtotal: Optional[float] = Field(default=None, description="Net taxable subtotal amount before tax")
    tax: Optional[float] = Field(default=None, description="Total tax amount (CGST + SGST or IGST)")
    total_amount: Optional[float] = Field(default=None, description="Final grand total payable amount")
    avg_confidence: float = Field(default=0.0)

def _extract_all_amounts(text: str) -> list[float]:
    """Extracts currency figures (e.g., %6,940.67 -> 6940.67), ignoring percentages."""
    cleaned = re.sub(r"\b\d+(?:\.\d+)?%", "", text)
    cleaned = re.sub(r"[$₹€£,%()\[\]]", "", cleaned)
    matches = re.findall(r"\b\d+\.\d{2}\b", cleaned)
    return [float(m) for m in matches]

def extract_with_regex(ocr_items: list[dict]) -> ReceiptData:
    if not ocr_items:
        return ReceiptData()

    sorted_items = sorted(ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0)))
    avg_conf = sum(item["confidence"] for item in sorted_items) / len(sorted_items)

    # Reconstruct horizontal lines (keeping both full line and left-half text for two-column invoices)
    lines = []
    current_line = []
    left_col_line = []
    line_confs = []
    last_y = None
    for item in sorted_items:
        x_pos = item.get("x_position", 0)
        if last_y is None or abs(item["y_position"] - last_y) <= 18:
            current_line.append(item["text"])
            if x_pos < 750:
                left_col_line.append(item["text"])
            line_confs.append(item["confidence"])
        else:
            lines.append((" ".join(current_line), " ".join(left_col_line), last_y, sum(line_confs) / len(line_confs)))
            current_line = [item["text"]]
            left_col_line = [item["text"]] if x_pos < 750 else []
            line_confs = [item["confidence"]]
        last_y = item["y_position"]
    if current_line:
        lines.append((" ".join(current_line), " ".join(left_col_line), last_y, sum(line_confs) / len(line_confs)))

    # 1. Vendor Name: Use left-column text right after "Sold By" (avoids right-column buyer name)
    vendor = "Unknown Vendor"
    for i, (line_txt, _, _, _) in enumerate(lines):
        if re.search(r"\bsold by\b", line_txt, re.I) and i + 1 < len(lines):
            seller_line = lines[i + 1][1].strip(" :|-")
            if len(seller_line) > 3:
                vendor = seller_line
                break

    if vendor == "Unknown Vendor":
        vendor_parts = []
        for line_txt, left_txt, _, line_conf in lines[:8]:
            if line_conf < 0.70 or len(left_txt) < 4:
                continue
            cleaned_header = re.split(r"\b(?:Tax Invoice|Bill of Supply|Cash Memo|Original for)\b", left_txt, flags=re.I)[0].strip(" :|-")
            if not cleaned_header or re.search(r"^(gst|gstin|fssai|name|date|bill|cashier|receipt|welcome|tel|\d+)", cleaned_header, re.I):
                if vendor_parts:
                    break
                continue
            vendor_parts.append(cleaned_header)
            if len(vendor_parts) == 2:
                break
        if vendor_parts:
            vendor = " ".join(vendor_parts)

    # 2. Date Extraction
    extracted_date = None
    date_patterns = [
        r"\b\d{1,2}[./-]\d{1,2}[./-](?:20\d{2})\b",
        r"\b(?:20\d{2})[./-]\d{1,2}[./-]\d{1,2}\b",
        r"\b\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s-](?:20\d{2}|\d{2})\b",
        r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2}\b(?![/-])",
    ]
    for line_txt, _, _, _ in lines:
        if "date" in line_txt.lower():
            for pattern in date_patterns:
                match = re.search(pattern, line_txt, re.IGNORECASE)
                if match:
                    extracted_date = match.group(0)
                    break
        if extracted_date:
            break

    if not extracted_date:
        for line_txt, _, _, _ in lines:
            for pattern in date_patterns:
                match = re.search(pattern, line_txt, re.IGNORECASE)
                if match:
                    extracted_date = match.group(0)
                    break
            if extracted_date:
                break

    # 3. Subtotal, Tax, and Total Extraction
    subtotal, tax, total_amount = None, None, None
    all_amounts = []

    for i, (line_txt, _, y_pos, _) in enumerate(lines):
        low = line_txt.lower()
        # Skip table column header rows
        if "unit price" in low or "tax rate" in low:
            continue

        amts = _extract_all_amounts(line_txt)
        all_amounts.extend(amts)

        combined_low = low
        if i > 0 and abs(y_pos - lines[i - 1][2]) <= 24 and "unit price" not in lines[i - 1][0].lower():
            combined_low = lines[i - 1][0].lower() + " " + low

        # Look for explicit TOTAL summary row (e.g., "TOTAL: ₹1,249.33 ₹8,190.00")
        if re.search(r"\b(?:grand total|total|amount due|net payable|net amt)\b", combined_low) and "sub" not in combined_low:
            if len(amts) >= 2:
                # Filter out misread ₹ symbol digits (e.g. ₹8,190 -> 28190) by picking reasonable pairs
                total_amount = amts[-1]
                tax = amts[-2]
            elif len(amts) == 1:
                total_amount = amts[0]
        elif any(k in combined_low for k in ["subtotal", "sub total", "taxable"]) and amts:
            subtotal = amts[-1]
        elif any(k in combined_low for k in ["cgst", "sgst", "igst", "vat"]) and amts and total_amount is None:
            tax = round((tax or 0.0) + amts[-1], 2)

    if total_amount is None and all_amounts:
        total_amount = max(all_amounts)

    if subtotal is None and total_amount is not None and tax is not None and total_amount > tax:
        subtotal = round(total_amount - tax, 2)

    return ReceiptData(
        vendor_name=vendor,
        date=extracted_date,
        subtotal=subtotal,
        tax=tax,
        total_amount=total_amount,
        avg_confidence=round(avg_conf, 3),
    )

def extract_with_llm(
    ocr_items: list[dict], api_key: str, page_images: Optional[list[np.ndarray]] = None
) -> ReceiptData:
    avg_conf = (
        sum(item["confidence"] for item in ocr_items) / len(ocr_items)
        if ocr_items
        else 0.0
    )

    sorted_items = sorted(ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0)))
    raw_text = "\n".join([item["text"] for item in sorted_items])

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are an expert Document AI system. Extract the exact vendor_name, date, subtotal, tax, "
        "and total_amount from the attached receipt/invoice image(s). "
        "Use the image visually as your primary source of truth, and cross-reference with the OCR text below. "
        "For Amazon/e-commerce invoices, extract the seller name under 'Sold By' as vendor_name, "
        "Net Amount as subtotal, Tax Amount as tax, and Grand Total as total_amount.\n\n"
        f"OCR Reference Text:\n{raw_text}"
    )

    contents = [prompt]
    if page_images:
        for img_arr in page_images[:4]:
            pil_img = Image.fromarray(img_arr)
            contents.append(pil_img)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config={
            "response_mime_type": "application/json",
            "response_schema": ReceiptData,
        },
    )

    parsed = ReceiptData.model_validate_json(response.text)
    parsed.avg_confidence = round(avg_conf, 3)
    return parsed
