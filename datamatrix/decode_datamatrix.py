#!/usr/bin/env python
"""
MaxiCode decoder with automatic background removal.
Uses the EXACT same sanitization as your Data-Matrix script.
"""

import cv2
import numpy as np
from zxingcpp import read_barcode, BarcodeFormat
import argparse

def sanitize_image(img):
    """Remove red/orange background, keep only the white label + MaxiCode."""
    # Convert to HSV for color-based masking
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define range for RED (same as your Data-Matrix script)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2

    # Invert: keep everything EXCEPT red
    fg_mask = cv2.bitwise_not(red_mask)

    # Clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    # Apply mask
    sanitized = cv2.bitwise_and(img, img, mask=fg_mask)

    # Convert to grayscale
    gray = cv2.cvtColor(sanitized, cv2.COLOR_BGR2GRAY)

    # Boost contrast (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Save debug versions
    cv2.imwrite("maxicode/debug_mask.png", fg_mask)
    cv2.imwrite("maxicode/debug_sanitized.png", sanitized)
    cv2.imwrite("maxicode/debug_enhanced.png", enhanced)

    return enhanced

def decode_zxing(img):
    """Try decoding MaxiCode using ZXing-cpp."""
    result = read_barcode(img, formats=BarcodeFormat.MaxiCode)
    if result and result.valid:
        return result.text
    return None

def main(image_path):
    print("MaxiCode Decoder + Background Sanitizer")
    print("=" * 50)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    print("Sanitizing image (removing red/orange background)...")
    clean_img = sanitize_image(img)
    print("Debug images saved: maxicode/debug_*.png")

    print("Decoding MaxiCode...")
    text = decode_zxing(clean_img)
    if text:
        print("\nSUCCESS! Decoded MaxiCode:")
        print("-" * 40)
        print(text)
        print("-" * 40)
        print("Track → https://www.ups.com/track?tracknum=" + text.split()[0])
    else:
        print("\nFailed to decode. Try:")
        print("   • Open 'maxicode/debug_enhanced.png' and verify MaxiCode is clear")
        print("   • Upload it to https://zxing.org/w/decode.jspx")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to the MaxiCode image")
    args = parser.parse_args()
    main(args.image)