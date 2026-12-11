import cv2
import numpy as np
import pytesseract
from pytesseract import Output

def run_ocr(
    original_img: np.ndarray, processed_img: np.ndarray
) -> tuple[list[dict], np.ndarray]:
    custom_config = r"--oem 3 --psm 6"
    data = pytesseract.image_to_data(
        processed_img, config=custom_config, output_type=Output.DICT
    )
    annotated_img = original_img.copy()
    extracted_items = []

    n_boxes = len(data["text"])
    for i in range(n_boxes):
        text = data["text"][i].strip()
        conf_raw = float(data["conf"][i])
        w, h = data["width"][i], data["height"][i]

        if not text or conf_raw < 0 or w < 6 or h < 6:
            continue

        confidence = round(conf_raw / 100.0, 3)
        x, y = data["left"][i], data["top"][i]

        color = (0, 200, 0) if confidence >= 0.75 else (0, 0, 255)
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), color, 2)

        extracted_items.append(
            {
                "text": text,
                "confidence": confidence,
                "y_position": y,
                "x_position": x,
            }
        )

    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    return extracted_items, annotated_rgb
