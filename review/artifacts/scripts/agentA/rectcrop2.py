import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from ocr_scanner.crop import rect_crop
H, W = 1200, 1600
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
img = np.stack([xx, yy, np.zeros_like(xx)], -1)  # float image whose pixels hold their own (x, y)
res = []
for ang in np.arange(-60, 61, 5):
    for nwords in (1, 4):
        t = np.deg2rad(ang); d = np.array([np.cos(t), np.sin(t)]); n = np.array([-np.sin(t), np.cos(t)])
        c0 = np.array([800., 600.]); pts = []
        for k in range(nwords):
            ctr = c0 + d * (k - (nwords-1)/2) * 120
            for sx, sy in ((-50,-15),(50,-15),(50,15),(-50,15)):
                pts.append(ctr + d*sx + n*sy)
        crop = rect_crop(img, np.array(pts), pad=0.0)
        h, w = crop.shape[:2]
        L, R = crop[h//2, 1, :2], crop[h//2, w-2, :2]
        T, B = crop[1, w//2, :2], crop[h-2, w//2, :2]
        res.append((int(ang), nwords, (h, w), round(float((R-L)@d),1), round(float((B-T)@n),1)))
for r in res: print(r)
