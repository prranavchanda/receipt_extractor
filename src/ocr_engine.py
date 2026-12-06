import cv2
import numpy as np
import pytesseract
from pytesseract import Output

def run_ocr(
    original_img: np.ndarray, processed_img: np.ndarray
) -> tuple[list[dict], np.ndarray]:
    """
    Runs Tesseract OCR on the preprocessed image and draws bounding boxes on the original image.
    Returns extracted items list and annotated RGB image.
    """
    data = pytesseract.image_to_data(processed_img, output_type=Output.DICT)
    annotated_img = original_img.copy()
    extracted_items = []

    n_boxes = len(data["text"])
    for i in range(n_boxes):
        text = data["text"][i].strip()
        conf_raw = float(data["conf"][i])

        # Skip empty tokens or non-text layout blocks (conf == -1)
        if not text or conf_raw < 0:
            continue

        confidence = round(conf_raw / 100.0, 3)
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]

        # Color code: Green if confidence >= 0.75, Red if low confidence
        color = (0, 200, 0) if confidence >= 0.75 else (0, 0, 255)
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), color, 2)

        extracted_items.append(
            {
                "text": text,
                "confidence": confidence,
                "y_position": y,
            }
        )

    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    return extracted_items, annotated_rgb
