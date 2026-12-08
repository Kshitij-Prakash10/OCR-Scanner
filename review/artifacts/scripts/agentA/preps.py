import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np, traceback
from ocr_scanner.handwriting import prep_line
from ocr_scanner import scriptclf
for shape in [(2,2,3),(2,500,3),(1,1,3),(500,2,3),(97,3,3),(300,8000,3),(40,100)]:
    a = np.random.default_rng(0).integers(0,255,shape).astype(np.uint8)
    for fn in (prep_line, scriptclf.prep):
        try:
            o = fn(a); print(fn.__name__, shape, "->", o.shape, o.dtype)
        except Exception as e:
            print(fn.__name__, shape, "ERROR", type(e).__name__, str(e)[:120])
# uniform white crop and uniform black crop
for v in (0, 255, 128):
    a = np.full((40, 200, 3), v, np.uint8)
    print("uniform", v, "prep_line unique:", np.unique(prep_line(a))[:5], "scriptclf unique:", np.unique(scriptclf.prep(a))[:5])
