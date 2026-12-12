import re
from typing import Optional
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from google import genai

class ReceiptData(BaseModel):
    vendor_name: str = Field(default="Unknown Vendor", description="Main store, seller, or company name")
    date: Optional[str] = Field(default=None, description="Invoice or order date")
    subtotal: Optional[float] = Field(default=None, description="Net taxable subtotal amount before tax")
    tax: Optional[float] = Field(default=None, description="Total tax amount (CGST + SGST or IGST)")
    total_amount: Optional[float] = Field(default=None, description="Final grand total payable amount")
    avg_confidence: float = Field(default=0.0)

def _extract_clean_amounts(text: str) -> list[float]:
    cleaned = re.sub(r"\b\d+(?:\.\d+)?%", "", text)
    cleaned = re.sub(r"[$₹€£,]", "", cleaned)
    matches = re.findall(r"\b\d+\.\d{2}\b", cleaned)
    return [float(m) for m in matches]

def extract_with_regex(ocr_items: list[dict], native_text: str = "") -> ReceiptData:
    avg_conf = (
        sum(item["confidence"] for item in ocr_items) / len(ocr_items)
        if ocr_items
        else 1.0
    )

    if native_text and len(native_text.strip()) > 30:
        raw_lines = [line.strip() for line in native_text.splitlines() if line.strip()]
        
        vendor = "Unknown Vendor"
        for i, line in enumerate(raw_lines):
            if re.search(r"\bsold by\b", line, re.I) and i + 1 < len(raw_lines):
                vendor = raw_lines[i + 1].strip(" :|-")
                break
        if vendor == "Unknown Vendor":
            for line in raw_lines[:6]:
                if len(line) > 3 and not re.search(r"^(tax invoice|bill of supply|original|page|\d+)", line, re.I):
                    vendor = line
                    break

        extracted_date = None
        date_patterns = [
            r"\b\d{1,2}[./-]\d{1,2}[./-](?:20\d{2})\b",
            r"\b(?:20\d{2})[./-]\d{1,2}[./-]\d{1,2}\b",
            r"\b\d{1,2}[\s-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s-](?:20\d{2}|\d{2})\b",
        ]
        for line in raw_lines:
            if "date" in line.lower():
                for pat in date_patterns:
                    m = re.search(pat, line, re.I)
                    if m:
                        extracted_date = m.group(0)
                        break
            if extracted_date:
                break
        if not extracted_date:
            for line in raw_lines:
                for pat in date_patterns:
                    m = re.search(pat, line, re.I)
                    if m:
                        extracted_date = m.group(0)
                        break
                if extracted_date:
                    break

        rupee_amounts = [
            float(m.replace(",", ""))
            for m in re.findall(r"(?:₹|Rs\.?|INR)\s*(\d[\d,]*\.\d{2})", native_text)
        ]
        
        total_amount, tax, subtotal = None, None, None
        for i, line in enumerate(raw_lines):
            if re.match(r"^total\s*:?$", line, re.I) or "grand total" in line.lower():
                block = " ".join(raw_lines[i : i + 4])
                block_amts = _extract_clean_amounts(block)
                if len(block_amts) >= 2:
                    total_amount = block_amts[-1]
                    tax = block_amts[-2]
                elif len(block_amts) == 1:
                    total_amount = block_amts[0]
                break

        if total_amount is None and rupee_amounts:
            total_amount = max(rupee_amounts)
        if tax is None and len(rupee_amounts) >= 3:
            unique_sorted = sorted(set(rupee_amounts))
            if len(unique_sorted) >= 3:
                total_amount = unique_sorted[-1]
                subtotal = unique_sorted[-2]
                tax = round(total_amount - subtotal, 2)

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

    if not ocr_items:
        return ReceiptData()

    sorted_items = sorted(ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0)))
    lines = []
    current_line, left_col, line_confs, last_y = [], [], [], None
    for item in sorted_items:
        x_pos = item.get("x_position", 0)
        if last_y is None or abs(item["y_position"] - last_y) <= 18:
            current_line.append(item["text"])
            if x_pos < 750:
                left_col.append(item["text"])
            line_confs.append(item["confidence"])
        else:
            lines.append((" ".join(current_line), " ".join(left_col), last_y, sum(line_confs) / len(line_confs)))
            current_line = [item["text"]]
            left_col = [item["text"]] if x_pos < 750 else []
            line_confs = [item["confidence"]]
        last_y = item["y_position"]
    if current_line:
        lines.append((" ".join(current_line), " ".join(left_col), last_y, sum(line_confs) / len(line_confs)))

    vendor_parts = []
    for _, left_txt, _, line_conf in lines[:8]:
        if line_conf < 0.70 or len(left_txt) < 4:
            continue
        if re.search(r"^(gst|gstin|fssai|name|date|bill|cashier|receipt|tax invoice|welcome|tel|\d+)", left_txt, re.I):
            if vendor_parts:
                break
            continue
        vendor_parts.append(left_txt)
        if len(vendor_parts) == 2:
            break
    vendor = " ".join(vendor_parts) if vendor_parts else "Unknown Vendor"

    extracted_date = None
    for line_txt, _, _, _ in lines:
        m = re.search(r"\b\d{1,2}[./-]\d{1,2}[./-](?:20\d{2}|\d{2})\b", line_txt)
        if m:
            extracted_date = m.group(0)
            break

    subtotal, tax, total_amount = None, None, None
    all_amounts = []
    for i, (line_txt, _, y_pos, _) in enumerate(lines):
        low = line_txt.lower()
        amts = _extract_clean_amounts(line_txt)
        all_amounts.extend(amts)
        combined_low = low
        if i > 0 and abs(y_pos - lines[i - 1][2]) <= 24:
            combined_low = lines[i - 1][0].lower() + " " + low

        if amts:
            if any(k in combined_low for k in ["subtotal", "sub total", "taxable"]):
                subtotal = amts[-1]
            elif any(k in combined_low for k in ["tax", "gst", "cgst", "sgst", "igst", "vat"]):
                tax = round((tax or 0.0) + amts[-1], 2)
            elif any(k in combined_low for k in ["total", "amount due", "grand total", "net payable"]) and "sub" not in combined_low:
                total_amount = amts[-1]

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
    ocr_items: list[dict], api_key: str, page_images: Optional[list[np.ndarray]] = None, native_text: str = ""
) -> ReceiptData:
    avg_conf = (
        sum(item["confidence"] for item in ocr_items) / len(ocr_items)
        if ocr_items
        else 1.0
    )

    reference_text = native_text.strip() if native_text.strip() else "\n".join(
        [item["text"] for item in sorted(ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0)))]
    )

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are an expert Document AI system. Extract the exact vendor_name, date, subtotal, tax, "
        "and total_amount from the attached receipt/invoice image(s) and text. "
        "For Amazon/e-commerce invoices, extract the seller name under 'Sold By' as vendor_name, "
        "Net Amount as subtotal, Tax Amount as tax, and Grand Total as total_amount.\n\n"
        f"Extracted Text:\n{reference_text}"
    )

    contents = [prompt]
    if page_images:
        for img_arr in page_images[:4]:
            contents.append(Image.fromarray(img_arr))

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
