import sys, time; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from ocr_scanner import common as c
from ocr_scanner.api import _line
for t in ["Heparin IU", "METFORMIN MG", "Vitamin D μg daily", "Insulin glargine IU nocte"]:
    ln = {"text": t, "handwriting_text": t, "script": "handwritten"}
    print(f"handwritten {t!r}: confirm_numbers={c.line_confirm_numbers(ln, flag_misread_digits=True)}")
print("v1 line via API:", _line({"text": "Name", "box": [0,0,1,1], "confidence": 0.9}))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/home/user/OCR-Scanner/src/ocr_scanner/weights/checkpoints/handwriting_v1", use_fast=False)
def rep4(s):
    ids = tok(s, add_special_tokens=False).input_ids
    grams = [tuple(ids[i:i+4]) for i in range(len(ids)-3)]
    return tok.convert_ids_to_tokens(ids), len(grams) != len(set(grams))
for s in ["1,000,000,000", "Tel 0800 000 000 000", "10 mg 10 mg 10 mg", "1 1 1 1 1 1", "2.5 mg / 2.5 mg / 2.5 mg", "11111111111111"]:
    print(repr(s), rep4(s))
from ocr_scanner import orientation as O
big = np.full((6000, 8000, 3), 255, np.uint8)
t = time.time(); r = O.rotate(big, 3.0); print("rotate 48MP by 3 deg:", round(time.time()-t, 2), "s, out", r.shape, round(r.nbytes/1e6), "MB")
