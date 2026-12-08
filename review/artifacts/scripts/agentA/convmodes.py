import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from PIL import Image
from ocr_scanner.pipeline import to_rgb
from ocr_scanner import orientation as O
rgb = Image.open("/home/user/OCR-Scanner/src/ocr_scanner/samples/printed_receipt.png").convert("RGB")
ref = np.asarray(rgb.convert("L")).astype(int)
def t(tag, im):
    try:
        o = to_rgb(im); a = np.asarray(o.convert("L")).astype(int)
        print(f"{tag:14} {im.mode:6} -> {o.mode} mean|diff| vs L = {np.abs(a-ref).mean():.1f}" if a.shape == ref.shape else f"{tag} -> {o.mode} {a.shape}")
    except Exception as e:
        print(f"{tag:14} {im.mode:6} -> ERROR {type(e).__name__}: {e}")
t("HSV", rgb.convert("HSV")); t("LAB", rgb.convert("LAB")); t("YCbCr", rgb.convert("YCbCr")); t("CMYK", rgb.convert("CMYK"))
a16 = ref.astype(np.uint16) * 257
t("I;16", Image.fromarray(a16, "I;16"))
b = Image.frombytes("I;16B", rgb.size, a16.astype(">u2").tobytes()); t("I;16B", b)
t("I (8-bit vals)", Image.fromarray(ref.astype(np.int32), "I"))
t("I (16-bit)", Image.fromarray(a16.astype(np.int32), "I"))
t("F 0..1", Image.fromarray((ref/255).astype(np.float32), "F"))
# 16-bit RGB PNG as Pillow opens it
import io
buf = io.BytesIO(); rgb.save(buf, "PNG"); 
for sz in [(0, 0), (0, 10), (1, 1)]:
    try:
        O.predict_k  # just letterbox, no model
        O.letterbox(np.zeros((sz[1], sz[0], 3), np.uint8)); print("letterbox", sz, "ok")
    except Exception as e:
        print("letterbox", sz, "ERROR", type(e).__name__, e)
