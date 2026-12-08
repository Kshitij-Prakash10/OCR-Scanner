import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import numpy as np
from PIL import Image
from ocr_scanner.pipeline import OcrPipeline
p = OcrPipeline.__new__(OcrPipeline)
p.use_scanner, p.scanner_model, p.name = False, None, "stub"
# detector: three words on line 1, one word on line 2 (relative coords, score)
p.det = lambda imgs: [{"words": np.array([[.1,.1,.2,.15,.9],[.25,.1,.35,.15,.9],[.4,.1,.5,.15,.9],[.1,.3,.2,.35,.9]])}]
reads = iter([("Take", .9), ("", .1), ("daily", .9), ("", .2)])  # docTR returns "" for crops it cannot read
p.rec = lambda crops: [next(reads) for _ in crops]
r = p.run(Image.new("RGB", (400, 400), "white"))
print("text:", repr(r["text"]))
print("lines:", [(l["text"], l["confidence"]) for l in r["lines"]])
print("word lines:", [w["line"] for w in r["words"]])
