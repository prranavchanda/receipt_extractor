from src.extractor import ReceiptData

def validate_receipt(data: ReceiptData, ocr_items: list[dict]) -> list[str]:
    """
    Runs automated business-logic and confidence guardrails.
    Returns a list of warning flags for Human-in-the-Loop (HITL) review.
    """
    warnings = []

    # 1. Overall confidence check
    if data.avg_confidence < 0.75:
        warnings.append(
            f"Low overall OCR confidence ({data.avg_confidence:.0%}). Image may be blurry or poorly lit."
        )

    # 2. Check for individual low-confidence tokens
    low_conf_tokens = [item["text"] for item in ocr_items if item["confidence"] < 0.65]
    if low_conf_tokens:
        sample = ", ".join(low_conf_tokens[:4])
        warnings.append(f"Low-confidence text detected ({sample}...). Verify extracted numbers.")

    # 3. Missing critical fields
    if not data.date:
        warnings.append("Missing transaction date. Please enter manually.")
    if data.total_amount is None:
        warnings.append("Could not detect a Total Amount. Manual review required.")

    # 4. Accounting math cross-check
    if data.subtotal is not None and data.tax is not None and data.total_amount is not None:
        expected_total = round(data.subtotal + data.tax, 2)
        if abs(expected_total - data.total_amount) > 0.05:
            warnings.append(
                f"Math mismatch: Subtotal ({data.subtotal}) + Tax ({data.tax}) = {expected_total}, "
                f"but Total is {data.total_amount}."
            )

    return warnings
