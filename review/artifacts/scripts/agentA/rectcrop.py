import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np, cv2
from ocr_scanner.crop import rect_crop, _text_axis
H, W = 1200, 1600
yy, xx = np.mgrid[0:H, 0:W]
img = np.stack([xx % 256, yy % 256, (xx // 256) * 16 + (yy // 256)], -1).astype(np.uint8)  # encodes position
# to decode: x = (B//16)*256 + R, y = (B%16)*256 + G
def decode(c):
    c = c.astype(int); return (c[...,2]//16)*256 + c[...,0], (c[...,2]%16)*256 + c[...,1]
bad = []
for ang in np.arange(-60, 61, 5):
    for nwords in (1, 4):
        # a line of nwords word boxes along direction ang (degrees, image coords: +ang slopes down to the right)
        t = np.deg2rad(ang); d = np.array([np.cos(t), np.sin(t)]); n = np.array([-np.sin(t), np.cos(t)])
        c0 = np.array([800., 600.])
        pts = []
        for k in range(nwords):
            ctr = c0 + d * (k - (nwords-1)/2) * 120
            for sx, sy in ((-50,-15),(50,-15),(50,15),(-50,15)):
                pts.append(ctr + d*sx + n*sy)
        pts = np.array(pts)
        crop = rect_crop(img, pts, pad=0.0)
        x, y = decode(crop)
        h, w = crop.shape[:2]
        # leftmost column centre vs rightmost column centre in source coords
        L = np.array([x[h//2, 2], y[h//2, 2]]); R = np.array([x[h//2, w-3], y[h//2, w-3]])
        along = (R - L) @ d
        bad.append((ang, nwords, crop.shape[:2], round(float(along),1)))
for b in bad: print(b)
