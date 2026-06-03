import re
import numpy as np
import cv2
from PIL import Image
import pytesseract

from backend.config import logger


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    h, w = img_cv.shape[:2]
    if w < 1000:
        scale = 1000 / max(w, 1)
        img_cv = cv2.resize(img_cv, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    return Image.fromarray(thresh)


def extract_text(image: Image.Image) -> str:
    logger.info("Running OCR pipeline")
    try:
        processed = preprocess_for_ocr(image)
        custom_config = "--oem 3 --psm 6"
        raw = pytesseract.image_to_string(processed, config=custom_config)
        text = re.sub(r"[^\w\s,.()\-/]", " ", raw)
        text = re.sub(r"\s+", " ", text).strip()
        logger.info(f"OCR extracted {len(text)} characters")
        return text
    except Exception as e:
        logger.error(f"OCR failed: {e}", exc_info=True)
        return ""
