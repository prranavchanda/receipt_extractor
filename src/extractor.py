import re
from typing import Optional
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from google import genai

class ReceiptData(BaseModel):
    vendor_name: str = Field(default="Unknown Vendor", description="Main store, merchant, or company name")
    date: Optional[str] = Field(default=None, description="Receipt or invoice date (e.g. DD/MM/YYYY or YYYY-MM-DD)")
    subtotal: Optional[float] = Field(default=None, description="Subtotal amount before tax")
    tax: Optional[float] = Field(default=None, description="Total tax amount (sum of CGST, SGST, IGST, or VAT)")
    total_amount: Optional[float] = Field(default=None, description="Final grand total payable amount")
    avg_confidence: float = Field(default=0.0)

def _extract_last_amount(text: str) -> Optional[float]:
    """Extracts the rightmost currency amount on a line, ignoring percentages and quantities."""
    # Remove percentages (e.g. 2.5%, 18%) and currency symbols
    cleaned = re.sub(r"\b\d+(?:\.\d+)?%", "", text)
    cleaned = re.sub(r"[$₹€£,]", "", cleaned)
    matches = re.findall(r"\b\d+\.\d{2}\b", cleaned)
    return float(matches[-1]) if matches else None

def extract_with_regex(ocr_items: list[dict]) -> ReceiptData:
    if not ocr_items:
        return ReceiptData()

    sorted_items = sorted(ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0)))
    avg_conf = sum(item["confidence"] for item in sorted_items) / len(sorted_items)

    # Reconstruct horizontal lines using high/medium confidence tokens
    lines = []
    current_line = []
    line_confs = []
    last_y = None
    for item in sorted_items:
        if last_y is None or abs(item["y_position"] - last_y) <= 18:
            current_line.append(item["text"])
            line_confs.append(item["confidence"])
        else:
            lines.append((" ".join(current_line), last_y, sum(line_confs) / len(line_confs)))
            current_line = [item["text"]]
            line_confs = [item["confidence"]]
        last_y = item["y_position"]
    if current_line:
        lines.append((" ".join(current_line), last_y, sum(line_confs) / len(line_confs)))

    # 1. Vendor Name: Combine top high-confidence header lines before GST/Date/Address
    vendor_parts = []
    for line_txt, _, line_conf in lines[:8]:
        if line_conf < 0.70 or len(line_txt) < 4:
            continue
        if re.search(r"^(gst|gstin|fssai|name|date|bill|cashier|receipt|tax invoice|welcome|tel|\d+)", line_txt, re.I):
            if vendor_parts:
                break
            continue
        vendor_parts.append(line_txt)
        if len(vendor_parts) == 2:
            break
    vendor = " ".join(vendor_parts) if vendor_parts else "Unknown Vendor"

    # 2. Date Extraction
    extracted_date = None
    date_patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-](?:20\d{2}|\d{2})\b",
        r"\b(?:20\d{2})[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s-](?:20\d{2}|\d{2})\b",
    ]
    for line_txt, _, _ in lines:
        for pattern in date_patterns:
            match = re.search(pattern, line_txt, re.IGNORECASE)
            if match:
                extracted_date = match.group(0)
                break
        if extracted_date:
            break

    # 3. Subtotal, Tax (CGST + SGST), and Total Extraction
    subtotal, tax, total_amount = None, None, None
    all_amounts = []

    for i, (line_txt, y_pos, _) in enumerate(lines):
        low = line_txt.lower()
        amt = _extract_last_amount(line_txt)

        # Handle split lines like "Sub" on one line and "Total 755.44" right below it
        combined_low = low
        if i > 0 and abs(y_pos - lines[i - 1][1]) <= 24:
            combined_low = lines[i - 1][0].lower() + " " + low

        if amt is not None:
            all_amounts.append(amt)
            if any(k in combined_low for k in ["subtotal", "sub total", "taxable"]):
                subtotal = amt
            elif any(k in combined_low for k in ["tax", "gst", "cgst", "sgst", "igst", "vat"]):
                tax = round((tax or 0.0) + amt, 2)
            elif any(k in combined_low for k in ["total", "amount due", "grand total", "net payable", "net amt"]) and "sub" not in combined_low:
                total_amount = amt

    if total_amount is None and all_amounts:
        total_amount = max(all_amounts)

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
        "Sum CGST + SGST into tax if separate. If subtotal or tax is not listed, leave them as null.\n\n"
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
