import time, traceback, numpy as np, json
from PIL import Image, ImageDraw
t=time.time()
from ocr_scanner.scanner import Scanner
sc = Scanner()
print("loaded in", round(time.time()-t,1), "s", flush=True)
rng = np.random.default_rng(0)
def text_img(w, h, mode="RGB"):
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im)
    d.text((5, max(0,h//2-5)), "Amlodipine 5 mg daily", fill="black")
    return im
cases = {
 "16x16 white": Image.new("RGB",(16,16),"white"),
 "16x16 black": Image.new("RGB",(16,16),"black"),
 "16x320 white": Image.new("RGB",(16,320),"white"),
 "320x16 text": text_img(320,16),
 "1x1": Image.new("RGB",(1,1),"white"),
 "3x200": Image.new("RGB",(3,200),"white"),
 "noise 64x64": Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8)),
 "12000x600 white (aspect 20)": Image.new("RGB",(12000,600),"white"),
 "text 400x60 L mode": text_img(400,60).convert("L"),
 "text 400x60 CMYK": text_img(400,60).convert("CMYK"),
 "text 400x60 P": text_img(400,60).convert("P"),
 "text 400x60 1-bit": text_img(400,60).convert("1"),
}
for name, im in cases.items():
    t=time.time()
    try:
        r = sc.run(im)
        print(f"{name:30s} OK text={r['text']!r} page={r['page']} pre={r['preprocessing'].get('quarter_turns')} scanner={r['scanner'].get('reason')} ({time.time()-t:.1f}s)", flush=True)
    except Exception as e:
        print(f"{name:30s} RAISES {type(e).__name__}: {e} ({time.time()-t:.1f}s)", flush=True)
        traceback.print_exc(limit=-3)
