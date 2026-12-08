import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from ocr_scanner import orientation as O
img = np.full((900, 700, 3), 255, np.uint8)
for r in range(80, 820, 40):
    for x in range(60, 640, 70):
        img[r:r+14, x:x+50] = 0
for a in (-12, -5, -2, 2, 5, 12):
    sk = O.rotate(img, a)
    est, gain = O.estimate_skew(sk)
    _, applied = O.deskew(sk)
    print(f"page turned {a:+} deg -> estimate {est:+.2f}, gain {gain:.2f}, deskew applied {applied:+.2f}")
