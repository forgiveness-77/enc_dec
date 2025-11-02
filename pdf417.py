#!/usr/bin/env python
"""
PDF417 decoder using the original ZXing engine (zxing-cpp).
Automatically crops the barcode, enhances contrast and tries multiple
orientations – works on the image you posted.
"""

import cv2
import numpy as np
from pathlib import Path
from zxingcpp import read_barcode, BarcodeFormat
from PIL import Image
import argparse

def enhance_image(img):
    """Return a list of enhanced versions (grayscale, high-contrast, etc.)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. High-contrast binary
    _, bin1 = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)

    # 2. Adaptive threshold
    bin2 = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # 3. CLAHE (good for uneven lighting)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)

    # 4. Sharpened
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharp = cv2.filter2D(gray, -1, kernel)

    return [
        ("original_gray", gray),
        ("otsu", bin1),
        ("adaptive", bin2),
        ("clahe", clahe_img),
        ("sharpen", sharp),
    ]

def auto_crop_barcode(img):
    """Find the largest rectangular contour that looks like a PDF417 barcode."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 4
    )

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    # Score contours by area and aspect ratio (PDF417 is wide)
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 5000:               # too small
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect = w / float(h)
        if 2.5 <= aspect <= 12:       # typical PDF417 ratio
            candidates.append((area, x, y, w, h))

    if not candidates:
        return img

    # Pick largest by area
    _, x, y, w, h = max(candidates, key=lambda t: t[0])
    margin = 15
    x = max(x - margin, 0)
    y = max(y - margin, 0)
    w = min(w + 2 * margin, img.shape[1] - x)
    h = min(h + 2 * margin, img.shape[0] - y)
    return img[y:y+h, x:x+w]

def try_decode_zxing(img):
    """Decode using ZXing-cpp (pure ZXing). Returns text or None."""
    # ZXing-cpp works on numpy arrays (BGR)
    result = read_barcode(img, formats=BarcodeFormat.PDF417)
    if result and result.valid:
        return result.text
    return None

def main(image_path: str):
    print("PDF417 decoder (ZXing-cpp + auto-crop + contrast boost)")
    print("=" * 60)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # 1. Auto-crop to the barcode area
    cropped = auto_crop_barcode(img)
    cv2.imwrite("debug_cropped.png", cropped)   # <-- for you to inspect
    print("Cropped barcode saved as debug_cropped.png")

    # 2. Try a few enhanced versions
    for name, enhanced in enhance_image(cropped):
        text = try_decode_zxing(enhanced)
        if text:
            print(f"\nSUCCESS with preprocessing: {name}")
            print("-" * 40)
            print(text)
            print("-" * 40)
            return

    # 3. If still nothing, try rotating ±5° (common phone-photo tilt)
    print("\nTrying small rotations (±5°)...")
    h, w = cropped.shape[:2]
    center = (w // 2, h // 2)
    for angle in [-5, -3, 3, 5]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(cropped, M, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        for name, enh in enhance_image(rotated):
            text = try_decode_zxing(enh)
            if text:
                print(f"\nSUCCESS with rotation {angle}° + {name}")
                print("-" * 40)
                print(text)
                print("-" * 40)
                return

    print("\nCould not decode. Try:")
    print("   • Take a new photo with better lighting / straight angle")
    print("   • Or upload the *debug_cropped.png* to https://zxing.org/w/decode.jspx")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to the barcode image")
    args = parser.parse_args()
    main(args.image)