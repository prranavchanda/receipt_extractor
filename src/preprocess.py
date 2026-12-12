import cv2
import fitz
import numpy as np

def get_pdf_page_count(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return len(doc)

def extract_native_pdf_text(pdf_bytes: bytes, page_num: int = 0) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_num = max(0, min(page_num, len(doc) - 1))
    return doc.load_page(page_num).get_text("text")

def _pdf_page_to_image_bytes(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_num = max(0, min(page_num, len(doc) - 1))
    page = doc.load_page(page_num)
    pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8))
    return pix.tobytes("png")

def _deskew(gray: np.ndarray) -> np.ndarray:
    # Run deskew math on a tiny 400px thumbnail for instant angle detection (~5ms)
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (400, int(h * (400 / w))))
    thresh = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 100:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.5 or abs(angle) > 15:
        return gray
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def preprocess_receipt(
    file_bytes: bytes, filename: str = "", page_num: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    is_pdf = filename.lower().endswith(".pdf")
    if is_pdf:
        file_bytes = _pdf_page_to_image_bytes(file_bytes, page_num=page_num)

    nparr = np.frombuffer(file_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    height, width = original.shape[:2]
    target_width = 1000
    if width != target_width:
        scale = target_width / width
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        original = cv2.resize(original, None, fx=scale, fy=scale, interpolation=interp)

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    if is_pdf:
        return original, gray

    deskewed = _deskew(gray)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cleaned = clahe.apply(deskewed)

    return original, cleaned
