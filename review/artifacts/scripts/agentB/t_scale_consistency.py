import numpy as np
from PIL import Image
from ocr_scanner.page import infer
syn = Image.open("/home/user/OCR-Scanner/tests/data/synthetic_photo_200004.png").convert("RGB")
import json; print(open("/home/user/OCR-Scanner/tests/data/synthetic_photo_200004.json").read()[:600])
m = infer.load_model()
for side in (600, 800, 1111, 1600, 2000, 2400, 3000):
    im = syn.resize((side, side), Image.BICUBIC)
    r = infer.detect(im, m)
    q = np.asarray(r["corners"]) * (1111/side)
    print(side, r["page_found"], round(r["confidence"],3), np.round(q,1).tolist())
for side in (1111, 4444):
    r = infer.scan(syn.resize((side,side), Image.BICUBIC))
    print("scan", side, np.round(np.array(r["corners"])*1111/side,1).tolist())
