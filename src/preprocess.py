import cv2
import numpy as np


def preprocess_receipt(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """
    Takes raw image bytes, returns:
    1. Original BGR image (for drawing bounding boxes later)
    2. Cleaned grayscale/thresholded image (for better OCR)
    """
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 1. Resize if image is too small (improves OCR on tiny receipt fonts)
    height, width = original.shape[:2]
    if width < 1000:
        scale = 1000 / width
        original = cv2.resize(
            original, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    # 2. Convert to grayscale
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # 3. Slight Gaussian blur to remove camera grain/noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Adaptive thresholding to remove uneven lighting/shadows
    cleaned = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,  # Block size
        10,  # Constant subtracted from mean
    )

    return original, cleaned
