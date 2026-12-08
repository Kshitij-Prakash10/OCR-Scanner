import sys, time, json; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from PIL import Image
from ocr_scanner.scanner import Scanner
S = "/home/user/OCR-Scanner/src/ocr_scanner/samples/"
t = time.time(); sc = Scanner(); print("load", round(time.time()-t,1), "s")
def summ(tag, r):
    print(f"== {tag}: page={r['page']} source={r['source']} pre={ {k:v for k,v in r['preprocessing'].items()} }")
    print("   scanner:", {k: r['scanner'].get(k) for k in ('used','reason','corners')})
    print("   text:", r['text'].replace('\n',' | ')[:200])
    return r
base_img = Image.open(S+"printed_receipt.png").convert("RGB")
r0 = summ("receipt", sc.run(base_img))
print("   models:", r0["models"])
# E1: large image -> boxes in downscaled pixels
big = base_img.resize((base_img.width*4, base_img.height*4), Image.LANCZOS)  # 3600 x 1680
r1 = summ("receipt x4 (3600x1680), quarter_turns 0", sc.run(big))
print("   first line box (x4 run):", r1["lines"][0]["box"], " expected in input px ~", [round(v*4,1) for v in r0["lines"][0]["box"]])
# E2: turned sample, corners/source_quad frame
r2 = summ("turned_page", sc.run(Image.open(S+"turned_page.png")))
print("   first word box:", r2["words"][0]["box"], "source_quad:", r2["words"][0]["source_quad"])
# photo page with scanner, turned 90 deg by us
ph = Image.open(S+"photo_page.jpg").convert("RGB")
r3 = summ("photo_page", sc.run(ph))
r4 = summ("photo_page rotated 90 CCW", sc.run(ph.rotate(90, expand=True)))
