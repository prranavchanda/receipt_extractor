import cv2
import fitz  # PyMuPDF
import numpy as np

def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Returns total number of pages in a PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return len(doc)

def _pdf_page_to_image_bytes(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """Renders a specific 0-indexed PDF page as a high-resolution PNG byte stream."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_num = max(0, min(page_num, len(doc) - 1))
    page = doc.load_page(page_num)
    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
    return pix.tobytes("png")

def preprocess_receipt(
    file_bytes: bytes, filename: str = "", page_num: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Takes raw image or PDF bytes (plus optional 0-indexed page_num), returns:
    1. Original BGR image (for drawing bounding boxes later)
    2. Cleaned grayscale/thresholded image (for better OCR)
    """
    if filename.lower().endswith(".pdf"):
        file_bytes = _pdf_page_to_image_bytes(file_bytes, page_num=page_num)

    nparr = np.frombuffer(file_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    height, width = original.shape[:2]
    if width < 1000:
        scale = 1000 / width
        original = cv2.resize(
            original, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    cleaned = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )

    return original, cleaned
