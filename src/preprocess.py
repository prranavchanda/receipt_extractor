import cv2
import fitz  # PyMuPDF
import numpy as np

def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Returns total number of pages in a PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return len(doc)

def _pdf_page_to_image_bytes(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """Renders a PDF page at crisp 300 DPI for high-accuracy OCR."""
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
    - PDFs: High-DPI grayscale.
    - Photos (JPG/PNG): Upscale + CLAHE contrast normalization + Bilateral denoise.
    """
    is_pdf = filename.lower().endswith(".pdf")
    if is_pdf:
        file_bytes = _pdf_page_to_image_bytes(file_bytes, page_num=page_num)

    nparr = np.frombuffer(file_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if is_pdf:
        cleaned = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        return original, cleaned

    # 1. Upscale low-res phone photos so small receipt fonts have enough pixels
    height, width = original.shape[:2]
    if width < 1400:
        scale = 1400 / width
        original = cv2.resize(
            original, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    # 2. Convert to grayscale
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # 3. Bilateral filter: removes paper grain/noise while keeping text edges sharp
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    # 4. CLAHE: evens out shadows without creating speckled black dots
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cleaned = clahe.apply(denoised)

    return original, cleaned
