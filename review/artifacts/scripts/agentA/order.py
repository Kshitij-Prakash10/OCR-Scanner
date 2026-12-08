import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from ocr_scanner.common import group_lines, page_text
# "Dose 10 mg/m" with a separately detected superscript "2" (top 4 px above the line), then the next line
boxes = np.array([[0, 100, 60, 120],    # Dose
                  [70, 100, 95, 120],   # 10
                  [105, 100, 160, 120], # mg/m
                  [162, 96, 170, 106],  # ² (superscript, its own box)
                  [0, 140, 60, 160]],   # next line
                 float)
texts = ["Dose", "10", "mg/m", "2", "Daily"]
print(group_lines(boxes)); print(repr(page_text(texts, boxes)))
# an opening quote mark detected on its own at the start of a line
boxes2 = np.array([[0, 98, 6, 106], [8, 100, 60, 120], [70, 100, 120, 120]], float)
print(group_lines(boxes2), repr(page_text(["“", "Take", "two"], boxes2)))
# skewed line (3 deg, no deskew): 8 words, 30 px high, 2000 px wide page
ang = np.deg2rad(3); rows = []
for line in range(3):
    for k in range(8):
        x = 50 + k*240; y = 100 + line*60 + x*np.tan(ang)
        rows.append([x, y, x+200, y+30])
b3 = np.array(rows, float)
t3 = [f"L{l}w{k}" for l in range(3) for k in range(8)]
print(page_text(t3, b3))
