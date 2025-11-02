#!/usr/bin/env python
"""
Aztec code decoder – robust pipeline (crop + CLAHE + Sauvola).
Works on your black-and-white Aztec image.
"""

import cv2
import numpy as np
from skimage.filters import threshold_sauvola
from zxingcpp import read_barcode, BarcodeFormat
from pyzbar import pyzbar
import argparse

# --------------------------------------------------------------
def crop_to_aztec(img_gray):
    """Crop to the largest dark square (Aztec bullseye)."""
    # Threshold
    _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img_gray

    # Largest contour by area
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    margin = 20
    x = max(x - margin, 0)
    y = max(y - margin, 0)
    w = min(w + 2*margin, img_gray.shape[1] - x)
    h = min(h + 2*margin, img_gray.shape[0] - y)
    return img_gray[y:y+h, x:x+w]

# --------------------------------------------------------------
def enhance_aztec(gray):
    """CLAHE + sharpen + Sauvola → pure B/W."""
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Sharpen
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)

    # Upscale if small
    if enhanced.shape[0] < 250:
        size = max(600, enhanced.shape[0] * 3)
        enhanced = cv2.resize(enhanced, (size, size), interpolation=cv2.INTER_CUBIC)

    # Sauvola
    thresh = threshold_sauvola(enhanced, window_size=25, k=0.2)
    binary = (enhanced > thresh).astype(np.uint8) * 255

    # Clean
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel2)

    return binary

# --------------------------------------------------------------
def decode_zxing(img):
    r = read_barcode(img, formats=BarcodeFormat.Aztec)
    return r.text if r and r.valid else None

def decode_pyzbar(img):
    objs = pyzbar.decode(img, symbols=[pyzbar.ZBarSymbol.AZTEC])
    for o in objs:
        return o.data.decode("utf-8")
    return None

# --------------------------------------------------------------
def main(image_path):
    print("Aztec Code Decoder – Black/White")
    print("="*45)

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)

    # 1. Crop
    cropped = crop_to_aztec(img)
    cv2.imwrite("aztec/debug_cropped.png", cropped)
    print("Cropped -> debug_cropped.png")

    # 2. Enhance
    binary = enhance_aztec(cropped)
    cv2.imwrite("aztec/debug_binary.png", binary)
    print("Enhanced -> debug_binary.png")

    # 3. Decode
    text = decode_zxing(binary) or decode_pyzbar(binary)

    if text:
        print("\nSUCCESS! Decoded Aztec Code:")
        print("-" * 40)
        print(text)
        print("-" * 40)
    else:
        print("\nFailed. Open debug files:")
        print("   debug_cropped.png – Aztec fully inside?")
        print("   debug_binary.png  – pure black/white?")
        print("\nUpload **debug_binary.png** to https://zxing.org/w/decode.jspx")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to Aztec image")
    args = parser.parse_args()
    main(args.image)