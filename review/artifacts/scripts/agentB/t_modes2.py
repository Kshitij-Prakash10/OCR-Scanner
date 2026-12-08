import io, numpy as np
from PIL import Image
im = Image.new("I;16",(0,0)); a = np.asarray(im, dtype=np.float64); print("zero I;16 asarray", a.shape, a.size)
# 16-bit grey PNG with 12-bit data
a12 = (np.linspace(0,4095,64).astype(np.uint16)[None].repeat(64,0))
b = io.BytesIO(); Image.fromarray(a12).save(b, "PNG"); b.seek(0)
p = Image.open(b); print("16-bit grey PNG opens as", p.mode)
from ocr_scanner.page.convert import to_rgb, to_rgb8
print(" to_rgb max", np.asarray(to_rgb(p)).max(), " to_rgb8 max", np.asarray(to_rgb8(p)).max())
# 16-bit grey with full range
a16 = (np.linspace(0,65535,64).astype(np.uint16)[None].repeat(64,0))
b = io.BytesIO(); Image.fromarray(a16).save(b, "PNG"); b.seek(0); p=Image.open(b); print("full16 PNG mode", p.mode, np.asarray(to_rgb8(p)).max())
# 16-bit RGB PNG: build manually via raw bytes not easy; check what Pillow opens 48-bit as using cv2 if available
try:
    import cv2
    rgb16 = np.zeros((32,32,3),np.uint16); rgb16[...,0]=65535
    ok, enc = cv2.imencode(".png", rgb16); p = Image.open(io.BytesIO(enc.tobytes())); print("48-bit PNG opens as", p.mode, np.asarray(to_rgb8(p)).reshape(-1,3)[0])
    rgba16 = np.zeros((32,32,4),np.uint16); rgba16[...,2]=65535; rgba16[...,3]=0
    ok, enc = cv2.imencode(".png", rgba16); p = Image.open(io.BytesIO(enc.tobytes())); print("64-bit RGBA PNG opens as", p.mode, np.asarray(to_rgb8(p)).reshape(-1,3)[0])
    la16 = np.zeros((32,32,2),np.uint16)
except Exception as e: print("cv2", e)
# LA 16-bit grey+alpha? PIL can't write; skip
# CMYK JPEG
b = io.BytesIO(); Image.new("CMYK",(32,32),(0,0,0,255)).save(b,"JPEG"); b.seek(0); p=Image.open(b); print("CMYK JPEG", p.mode, np.asarray(to_rgb8(p)).reshape(-1,3)[0])
