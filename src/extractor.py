import os
import re
from typing import Optional
from pydantic import BaseModel, Field
from google import genai

class ReceiptData(BaseModel):
    vendor_name: str = Field(default="Unknown Vendor", description="Main store or company name, not parent company tagline")
    date: Optional[str] = Field(default=None, description="Invoice or receipt date in DD/MM/YYYY or YYYY-MM-DD format")
    subtotal: Optional[float] = Field(default=None, description="Amount before tax")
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

    sorted_items = sorted(ocr_items, key=lambda x: x["y_position"])
    avg_conf = sum(item["confidence"] for item in sorted_items) / len(sorted_items)

    # Improved Vendor heuristic: skip generic taglines like "Subsidiary of..."
    vendor = "Unknown Vendor"
    for item in sorted_items[:5]:
        txt = item["text"]
        if len(txt) > 3 and not re.search(r"^(receipt|tax invoice|original|subsidiary|welcome|tel|date|gstin|\d+)", txt, re.I):
            vendor = txt
            break

    # Stricter Date regex (requires 2-digit or 4-digit year like 2024, 2025, 2026)
    extracted_date = None
    date_patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-](?:20\d{2}|\d{2})\b",
        r"\b(?:20\d{2})[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s-](?:20\d{2}|\d{2})\b",
    ]
    for item in sorted_items:
        for pattern in date_patterns:
            match = re.search(pattern, item["text"], re.IGNORECASE)
            if match:
                extracted_date = match.group(0)
                break
        if extracted_date:
            break

    subtotal, tax, total_amount = None, None, None
    all_amounts = []

    for i, item in enumerate(sorted_items):
        txt = item["text"].lower()
        amt = _extract_amount(item["text"])

        if amt is None and i + 1 < len(sorted_items):
            if abs(sorted_items[i + 1]["y_position"] - item["y_position"]) < 30:
                amt = _extract_amount(sorted_items[i + 1]["text"])

        if amt is not None:
            all_amounts.append(amt)
            if any(k in txt for k in ["subtotal", "sub total", "taxable"]):
                subtotal = amt
            elif any(k in txt for k in ["tax", "gst", "cgst", "sgst", "igst", "vat"]) and "%" not in txt:
                tax = round((tax or 0.0) + amt, 2)
            elif any(k in txt for k in ["total", "amount due", "grand total", "net payable"]) and "sub" not in txt:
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

def extract_with_llm(ocr_items: list[dict], api_key: str) -> ReceiptData:
    if not ocr_items:
        return ReceiptData()

    sorted_items = sorted(ocr_items, key=lambda x: x["y_position"])
    avg_conf = sum(item["confidence"] for item in sorted_items) / len(sorted_items)
    raw_text = "\n".join([f"[y={item['y_position']}] {item['text']}" for item in sorted_items])

    client = genai.Client(api_key=api_key)
    prompt = (
        "Extract structured invoice/receipt fields from this OCR output. "
        "Note that items are ordered roughly top-to-bottom with y-coordinates.\n\n"
        f"{raw_text}"
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": ReceiptData,
        },
    )

    parsed = ReceiptData.model_validate_json(response.text)
    parsed.avg_confidence = round(avg_conf, 3)
    return parsed
