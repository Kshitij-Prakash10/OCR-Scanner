import sys, threading, importlib
from PIL import Image
sys.setswitchinterval(1e-6)
hits = 0
for trial in range(200):
    import ocr_scanner.page.features as F
    F.FEATURE_NAMES.clear()
    img = Image.new("RGB", (64, 48), (128, 128, 128))
    bar = threading.Barrier(4)
    def go():
        bar.wait(); F.compute(img)
    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    if len(F.FEATURE_NAMES) != 39:
        hits += 1
        if hits == 1: print("trial", trial, "FEATURE_NAMES has", len(F.FEATURE_NAMES), "entries; next compute() width:", F.compute(img)[0].shape)
print("races hit:", hits, "of 200")
