import cv2
import fitz  # PyMuPDF
import numpy as np

def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Returns total number of pages in a PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return len(doc)

def _pdf_page_to_image_bytes(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """Renders a PDF page at crisp 300 DPI (zoom ~4.16x) for high-accuracy OCR."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_num = max(0, min(page_num, len(doc) - 1))
    page = doc.load_page(page_num)
    pix = page.get_pixmap(matrix=fitz.Matrix(3.5, 3.5))
    return pix.tobytes("png")

def preprocess_receipt(
    file_bytes: bytes, filename: str = "", page_num: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Routes digital PDFs and camera photos through tailored preprocessing:
    - PDFs: High-DPI grayscale (preserves thin anti-aliased fonts).
    - Photos (JPG/PNG): Resize + Gaussian blur + adaptive thresholding (removes shadows).
    """
    is_pdf = filename.lower().endswith(".pdf")
    if is_pdf:
        file_bytes = _pdf_page_to_image_bytes(file_bytes, page_num=page_num)

    nparr = np.frombuffer(file_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if is_pdf:
        # Digital PDFs are already clean; keep crisp grayscale without eroding thin text
        cleaned = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        return original, cleaned

    # Camera photo cleanup pipeline
    height, width = original.shape[:2]
    if width < 1200:
        scale = 1200 / width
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
