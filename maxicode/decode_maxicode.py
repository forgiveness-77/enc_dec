#!/usr/bin/env python
"""
Sanitize + Decode + Extract MaxiCode (pyzbar + PIL)
Uses same sanitization as your Data-Matrix red-background script.
"""

import cv2
import numpy as np
from pyzbar.pyzbar import decode
from PIL import Image
import argparse
import os
import re

# --------------------------------------------------------------
def sanitize_image(image_path):
    """Remove background, crop, enhance → return PIL image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {image_path}")

    # --- HSV + remove red/orange background ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 50, 50])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([160, 50, 50])
    upper2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    bg_mask = mask1 + mask2
    fg_mask = cv2.bitwise_not(bg_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    clean = cv2.bitwise_and(img, img, mask=fg_mask)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    # --- Crop to MaxiCode ---
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        margin = 30
        x = max(x - margin, 0)
        y = max(y - margin, 0)
        w = min(w + 2*margin, gray.shape[1] - x)
        h = min(h + 2*margin, gray.shape[0] - y)
        gray = gray[y:y+h, x:x+w]

    # --- CLAHE contrast boost ---
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # --- Save debug ---
    os.makedirs("maxicode", exist_ok=True)
    cv2.imwrite("maxicode/debug_enhanced.png", enhanced)

    # --- Return as PIL ---
    return Image.fromarray(enhanced)

# --------------------------------------------------------------
def decode_maxicode(pil_img):
    """Decode using pyzbar."""
    objs = decode(pil_img)
    for obj in objs:
        if obj.type.lower() == "maxicode":
            return obj.data.decode("utf-8")
    return None

# --------------------------------------------------------------
def extract_maxicode_info(data):
    """Parse UPS MaxiCode format."""
    if not data:
        return None

    # UPS MaxiCode: 1Z9999999999999999 UPSN 123456E 089 001/001 Y UPS
    pattern = r"(1Z[0-9A-Z]{16})\s+(\w+)\s+(\w+)\s+(\d{3})\s+(\d+\/\d+)\s+(\w)\s+(\w+)"
    match = re.search(pattern, data)

    if match:
        return {
            "Tracking": match.group(1),
            "Service": match.group(2),
            "ZIP": match.group(3),
            "Country": match.group(4),
            "Package": match.group(5),
            "Class": match.group(6),
            "Carrier": match.group(7),
            "Raw": data
        }
    return {"Raw": data}

# --------------------------------------------------------------
def main(image_path):
    print("MaxiCode: Sanitize + Decode + Extract (pyzbar)")
    print("=" * 55)

    # 1. Sanitize
    print(f"Sanitizing: {image_path}")
    enhanced_pil = sanitize_image(image_path)
    print("Enhanced → maxicode/debug_enhanced.png")

    # 2. Decode
    print("Decoding with pyzbar...")
    text = decode_maxicode(enhanced_pil)

    if not text:
        print("Failed. Upload maxicode/debug_enhanced.png to https://zxing.org/w/decode.jspx")
        return

    # 3. Extract
    print("\nSUCCESS! MaxiCode Decoded:")
    print("-" * 50)
    print(f"Raw: {text}")
    print("-" * 50)

    info = extract_maxicode_info(text)
    if "Tracking" in info:
        print("UPS TRACKING INFO:")
        print(f"  Tracking #: {info['Tracking']}")
        print(f"  ZIP:        {info['ZIP']}")
        print(f"  Package:    {info['Package']}")
        print(f"  Carrier:    {info['Carrier']}")
        print(f"  Track → https://www.ups.com/track?tracknum={info['Tracking']}")
    else:
        print("Not a standard UPS MaxiCode.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to MaxiCode image (e.g. maxicode/maxicode.png)")
    args = parser.parse_args()
    main(args.image)