import cv2
import fitz  # PyMuPDF
import numpy as np

def _pdf_to_image_bytes(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """Renders a PDF page as a high-resolution PNG byte stream."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if page_num >= len(doc):
        page_num = 0
    page = doc.load_page(page_num)
    # 200 DPI (matrix=2.0) gives sharp text for Tesseract OCR
    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
    return pix.tobytes("png")

def preprocess_receipt(file_bytes: bytes, filename: str = "") -> tuple[np.ndarray, np.ndarray]:
    """
    Takes raw image or PDF bytes, returns:
    1. Original BGR image (for drawing bounding boxes later)
    2. Cleaned grayscale/thresholded image (for better OCR)
    """
    if filename.lower().endswith(".pdf"):
        file_bytes = _pdf_to_image_bytes(file_bytes)

    nparr = np.frombuffer(file_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 1. Resize if image is too small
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
        21,
        10,
    )

    return original, cleaned
