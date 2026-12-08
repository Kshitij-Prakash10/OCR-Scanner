import sys, time; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np, torch
from PIL import Image
from ocr_scanner.handwriting import HandwritingReader
hw = HandwritingReader()
print("generation_config.use_cache =", hw.model.generation_config.use_cache, "| config.use_cache =", getattr(hw.model.config, "use_cache", None), getattr(hw.model.config.decoder, "use_cache", None))
im = np.asarray(Image.open("/home/user/OCR-Scanner/src/ocr_scanner/samples/handwriting_note.png").convert("RGB"))
h = im.shape[0]; lines = [im[: h//2], im[h//2:]]
for uc in (False, True, False, True):
    hw.model.generation_config.use_cache = uc
    t = time.time(); out = hw.read(lines); dt = time.time() - t
    print(f"use_cache={uc}: {dt:.2f}s  {out}")
