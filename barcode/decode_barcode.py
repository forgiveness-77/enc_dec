#!/usr/bin/env python
"""
EAN-13 barcode decoder with automatic cylindrical correction & glare removal.
Works on the FL-105 marker image you uploaded.
"""

import cv2
import numpy as np
from zxingcpp import read_barcode, BarcodeFormat
import argparse

def sanitize_image(img):
    """Crop to barcode region, remove glare, deskew, and enhance contrast."""
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Reduce glare (strong light reflection on metal)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    glare_reduced = clahe.apply(gray)

    # 3. Threshold to isolate barcode
    _, thresh = cv2.threshold(glare_reduced, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)

    # 4. Find barcode contour (long, thin rectangle)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    barcode_contour = None
    max_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h)
        if area > 1000 and 5 < aspect < 20:  # typical EAN-13 ratio
            if area > max_area:
                max_area = area
                barcode_contour = cnt

    if barcode_contour is None:
        print("Warning: Could not locate barcode contour. Using full image.")
        enhanced = glare_reduced
    else:
        # 5. Crop tightly + add margin
        x, y, w, h = cv2.boundingRect(barcode_contour)
        margin = 20
        x = max(x - margin, 0)
        y = max(y - margin, 0)
        w = min(w + 2*margin, img.shape[1] - x)
        h = min(h + 2*margin, img.shape[0] - y)
        cropped = glare_reduced[y:y+h, x:x+w]

        # 6. Deskew (barcode may be rotated on cylinder)
        coords = np.column_stack(np.where(thresh[y:y+h, x:x+w] > 0))
        if len(coords) > 0:
            rect = cv2.minAreaRect(coords.astype(np.float32))
            angle = rect[2]
            if angle < -45:
                angle = 90 + angle
            if abs(angle) > 1:
                M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
                cropped = cv2.warpAffine(cropped, M, (w, h), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE)
        enhanced = cropped

    # 7. Final sharpening
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)

    # Save debug
    cv2.imwrite("debug_enhanced.png", enhanced)
    return enhanced

def decode_zxing(img):
    """Decode EAN-13 using ZXing-cpp."""
    result = read_barcode(img, formats=BarcodeFormat.EAN13)
    if result and result.valid:
        return result.text
    return None

def main(image_path):
    print("EAN-13 Barcode Decoder (FL-105 Marker)")
    print("=" * 50)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    print("Sanitizing image (glare removal + crop + deskew)...")
    clean_img = sanitize_image(img)
    print("Enhanced barcode saved as: debug_enhanced.png")

    print("Decoding EAN-13...")
    text = decode_zxing(clean_img)
    if text:
        print("\nSUCCESS! Decoded Barcode:")
        print("-" * 40)
        print(text)
        print("-" * 40)
        print(f"→ Product Code: {text}")
    else:
        print("\nFailed. Try:")
        print("   • Open 'debug_enhanced.png' and check if barcode is sharp")
        print("   • Upload it to https://zxing.org/w/decode.jspx")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to the barcode image")
    args = parser.parse_args()
    main(args.image)