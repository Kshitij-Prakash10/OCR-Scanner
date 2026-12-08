import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from ocr_scanner.common import group_lines
# A4-like page read at ~1000 px width: 12 lines, 22 px text, 36 px line pitch, 6 words per line
def mixed(deg, width=1000, h=22, pitch=36, nwords=6):
    t = np.tan(np.deg2rad(deg)); rows, lab = [], []
    for l in range(12):
        for k in range(nwords):
            x = 40 + k*(width-80)/nwords; y = 100 + l*pitch + x*t
            rows.append([x, y, x + (width-80)/nwords - 25, y + h]); lab.append(l)
    lines = group_lines(np.array(rows))
    return sum(len({lab[i] for i in ln}) > 1 for ln in lines), len(lines)
for d in (0, 0.5, 1, 1.5, 2, 3, 5):
    print(f"{d:4} deg: output lines mixing words of different text lines = {mixed(d)[0]}, output lines = {mixed(d)[1]} (true 12)")
