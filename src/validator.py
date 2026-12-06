import re
from src.extractor import ReceiptData

def validate_receipt(data: ReceiptData, ocr_items: list[dict]) -> list[str]:
    """
    Runs calibrated business-logic and confidence guardrails.
    Returns a list of warning flags for Human-in-the-Loop (HITL) review.
    """
    warnings = []

    # Filter out single-character punctuation noise and long alphanumeric IDs (GSTIN/Order IDs)
    meaningful_items = [
        item for item in ocr_items
        if len(item["text"]) >= 2
        and re.search(r"[A-Za-z0-9]", item["text"])
        and len(item["text"]) < 14
    ]

    effective_conf = (
        sum(i["confidence"] for i in meaningful_items) / len(meaningful_items)
        if meaningful_items
        else data.avg_confidence
    )

    # 1. Calibrated Tesseract confidence check (0.65 is standard for real-world invoices)
    if effective_conf < 0.65:
        warnings.append(
            f"Low overall OCR confidence ({effective_conf:.0%}). Image may be blurry or poorly lit."
        )

    # 2. Flag low-confidence currency/amount tokens specifically
    low_conf_amounts = [
        item["text"]
        for item in meaningful_items
        if item["confidence"] < 0.60 and re.search(r"\d+\.\d{2}", item["text"])
    ]
    if low_conf_amounts:
        sample = ", ".join(low_conf_amounts[:4])
        warnings.append(f"Uncertain price figures detected ({sample}). Verify extracted numbers.")

    # 3. Missing critical fields
    if not data.date:
        warnings.append("Missing transaction date. Please enter manually.")
    if data.total_amount is None or data.total_amount == 0.0:
        warnings.append("Could not detect a Total Amount. Manual review required.")

    # 4. Accounting math cross-check
    if data.subtotal is not None and data.tax is not None and data.total_amount is not None:
        if data.subtotal > 0 and data.total_amount > 0:
            expected_total = round(data.subtotal + data.tax, 2)
            if abs(expected_total - data.total_amount) > 0.05:
                warnings.append(
                    f"Math mismatch: Subtotal ({data.subtotal}) + Tax ({data.tax}) = {expected_total}, "
                    f"but Total is {data.total_amount}."
                )

    return warnings
