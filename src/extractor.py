import io
import re
from typing import Optional
import cv2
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

def _extract_amount(text: str) -> Optional[float]:
    cleaned = re.sub(r"[$₹€£,\s]", "", text)
    match = re.search(r"\b\d+\.\d{2}\b", cleaned)
    return float(match.group(0)) if match else None

def extract_with_regex(ocr_items: list[dict]) -> ReceiptData:
    if not ocr_items:
        return ReceiptData()

    # Group tokens on the same horizontal line (within 18px) and read left-to-right
    sorted_items = sorted(ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0)))
    avg_conf = sum(item["confidence"] for item in sorted_items) / len(sorted_items)

    # Reconstruct full lines from individual word boxes
    lines = []
    current_line = []
    last_y = None
    for item in sorted_items:
        if last_y is None or abs(item["y_position"] - last_y) <= 18:
            current_line.append(item["text"])
        else:
            lines.append((" ".join(current_line), last_y))
            current_line = [item["text"]]
        last_y = item["y_position"]
    if current_line:
        lines.append((" ".join(current_line), last_y))

    vendor = "Unknown Vendor"
    for line_txt, _ in lines[:6]:
        if len(line_txt) > 3 and not re.search(r"^(receipt|tax invoice|original|subsidiary|welcome|tel|phone|date|gstin|\d+)", line_txt, re.I):
            vendor = line_txt
            break

    extracted_date = None
    date_patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-](?:20\d{2}|\d{2})\b",
        r"\b(?:20\d{2})[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s-](?:20\d{2}|\d{2})\b",
    ]
    for line_txt, _ in lines:
        for pattern in date_patterns:
            match = re.search(pattern, line_txt, re.IGNORECASE)
            if match:
                extracted_date = match.group(0)
                break
        if extracted_date:
            break

    subtotal, tax, total_amount = None, None, None
    all_amounts = []

    for line_txt, _ in lines:
        low = line_txt.lower()
        amt = _extract_amount(line_txt)
        if amt is not None:
            all_amounts.append(amt)
            if any(k in low for k in ["subtotal", "sub total", "taxable"]):
                subtotal = amt
            elif any(k in low for k in ["tax", "gst", "cgst", "sgst", "igst", "vat"]) and "%" not in low:
                tax = round((tax or 0.0) + amt, 2)
            elif any(k in low for k in ["total", "amount due", "grand total", "net payable", "net amt"]) and "sub" not in low:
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
        "If subtotal or tax is not explicitly listed, leave them as null.\n\n"
        f"OCR Reference Text:\n{raw_text}"
    )

    contents = [prompt]
    if page_images:
        for img_arr in page_images[:4]:  # Send up to 4 pages visually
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
