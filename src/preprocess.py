import cv2
import fitz  # PyMuPDF
import numpy as np

def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Returns total number of pages in a PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return len(doc)

def _pdf_page_to_image_bytes(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """Renders a PDF page at fast, crisp 150-200 DPI."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_num = max(0, min(page_num, len(doc) - 1))
    page = doc.load_page(page_num)
    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
    return pix.tobytes("png")

def preprocess_receipt(
    file_bytes: bytes, filename: str = "", page_num: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast preprocessing pipeline optimized for cloud CPUs:
    - Resizes large phone photos down to 1200px width (6x speedup).
    - Applies fast CLAHE contrast enhancement for uneven lighting.
    """
    is_pdf = filename.lower().endswith(".pdf")
    if is_pdf:
        file_bytes = _pdf_page_to_image_bytes(file_bytes, page_num=page_num)

    nparr = np.frombuffer(file_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Normalize width to ~1200px (upscales tiny images, downscales huge 12MP phone photos)
    height, width = original.shape[:2]
    target_width = 1200
    if width != target_width:
        scale = target_width / width
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        original = cv2.resize(original, None, fx=scale, fy=scale, interpolation=interp)

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    if is_pdf:
        return original, gray

    # Fast denoise + CLAHE for camera photos (~50ms on CPU)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cleaned = clahe.apply(blurred)

    return original, cleaned
