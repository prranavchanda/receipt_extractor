import io
from typing import Optional
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

class ReceiptData(BaseModel):
    vendor_name: str = Field(default="Unknown Vendor", description="Main store, seller, or company name")
    date: Optional[str] = Field(default=None, description="Invoice or order date (e.g. DD/MM/YYYY or YYYY-MM-DD)")
    subtotal: Optional[float] = Field(default=None, description="Net taxable subtotal amount before tax")
    tax: Optional[float] = Field(default=None, description="Total tax amount (sum of CGST, SGST, IGST, or VAT)")
    total_amount: Optional[float] = Field(default=None, description="Final grand total payable amount")
    avg_confidence: float = Field(default=0.0)

def _compress_to_jpeg_part(img_arr: np.ndarray) -> types.Part:
    """Compresses numpy image array to lightweight JPEG bytes for fast API upload."""
    pil_img = Image.fromarray(img_arr).convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=80, optimize=True)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

def extract_structured_data(
    ocr_items: list[dict],
    api_key: str,
    model_name: str = "gemini-3.5-flash-lite",
    page_images: Optional[list[np.ndarray]] = None,
    native_text: str = "",
) -> ReceiptData:
    avg_conf = (
        sum(item["confidence"] for item in ocr_items) / len(ocr_items)
        if ocr_items
        else 1.0
    )

    reference_text = (
        native_text.strip()
        if native_text.strip()
        else "\n".join(
            [
                item["text"]
                for item in sorted(
                    ocr_items, key=lambda x: (x["y_position"] // 18, x.get("x_position", 0))
                )
            ]
        )
    )

    client = genai.Client(api_key=api_key)
    prompt = (
        "Extract the exact vendor_name, date, subtotal, tax, and total_amount from the attached receipt/invoice. "
        "Use the image visually as your primary source of truth, cross-referenced with the text below. "
        "For e-commerce invoices (Amazon/Flipkart), extract the seller under 'Sold By' as vendor_name, "
        "Net Amount as subtotal, total tax (CGST + SGST + IGST) as tax, and Grand Total as total_amount. "
        "If subtotal or tax is not listed on a simple receipt, leave them as null.\n\n"
        f"Extracted Text:\n{reference_text}"
    )

    contents = [prompt]
    if page_images:
        for img_arr in page_images[:4]:
            contents.append(_compress_to_jpeg_part(img_arr))

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config={
            "response_mime_type": "application/json",
            "response_schema": ReceiptData,
        },
    )

    parsed = ReceiptData.model_validate_json(response.text)
    parsed.avg_confidence = round(avg_conf, 3)
    return parsed
