import sys, time, io, traceback; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from PIL import Image
from ocr_scanner.scanner import Scanner
S = "/home/user/OCR-Scanner/src/ocr_scanner/samples/"
sc = Scanner()
rgb = Image.open(S+"printed_receipt.png").convert("RGB")
def show(tag, im):
    try:
        t=time.time(); r = sc.run(im); print(f"{time.time()-t:6.1f}s {tag:28} mode={im.mode:6} -> {r['text']!r}"[:170])
    except Exception as e:
        print(f"{tag:28} mode={im.mode:6} -> ERROR {type(e).__name__}: {str(e)[:150]}")
show("RGB", rgb)
show("L", rgb.convert("L"))
show("1 (bilevel)", rgb.convert("1"))
show("P", rgb.convert("P"))
show("CMYK", rgb.convert("CMYK"))
show("YCbCr", rgb.convert("YCbCr"))
show("HSV", rgb.convert("HSV"))
show("LAB", rgb.convert("LAB"))
a = np.asarray(rgb.convert("L")).astype(np.uint16) * 257
show("I;16", Image.fromarray(a, "I;16"))
show("I;16B", Image.fromarray(a.astype(">u2"), "I;16B") if True else None)
show("F 0..1", Image.fromarray(np.asarray(rgb.convert("L")).astype(np.float32)/255, "F"))
rgba = rgb.convert("RGBA"); A = np.asarray(rgba).copy(); A[...,3] = 0; A[...,:3] = 0
A[100:300, 50:850, 3] = 255  # only a band opaque with black colour under transparent area
show("RGBA transparent bg", Image.fromarray(A, "RGBA"))
show("LA", rgb.convert("LA"))
show("PA", rgb.convert("RGBA").convert("PA") if hasattr(Image, "Palette") else rgb)
# tiny, blank, black, 1 px wide
show("16x16 white", Image.new("RGB", (16,16), "white"))
show("1x1", Image.new("RGB", (1,1), "white"))
show("blank 1000x1000", Image.new("RGB", (1000,1000), "white"))
show("black 800x600", Image.new("RGB", (800,600), "black"))
show("inverted (white text on black)", Image.fromarray(255-np.asarray(rgb)))
show("3000x20 strip", Image.new("RGB", (3000,20), "white"))
show("20x3000 strip", Image.new("RGB", (20,3000), "white"))
show("0-size", Image.new("RGB", (0,0)))
