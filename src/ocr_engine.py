import cv2
import easyocr
import numpy as np

# Initialize reader once (downloads English model ~80MB on first run)
reader = easyocr.Reader(["en"], gpu=False)


def run_ocr(
    original_img: np.ndarray, processed_img: np.ndarray
) -> tuple[list[dict], np.ndarray]:
    """
    Runs OCR on the preprocessed image and draws bounding boxes on the original image.
    Returns extracted items list and annotated image.
    """
    results = reader.readtext(processed_img)
    annotated_img = original_img.copy()
    extracted_items = []

    for bbox, text, confidence in results:
        # bbox is 4 corner points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        top_left = tuple(map(int, bbox[0]))
        bottom_right = tuple(map(int, bbox[2]))

        # Color code: Green if confidence >= 0.75, Red if low confidence
        color = (0, 200, 0) if confidence >= 0.75 else (0, 0, 255)
        cv2.rectangle(annotated_img, top_left, bottom_right, color, 2)

        extracted_items.append(
            {
                "text": text.strip(),
                "confidence": round(float(confidence), 3),
                "y_position": top_left[1],  # Useful later for sorting lines top-to-bottom
            }
        )

    # Convert BGR (OpenCV default) to RGB (Streamlit/PIL display format)
    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    return extracted_items, annotated_rgb
