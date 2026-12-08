import sys, os, tempfile; sys.path.insert(0, "/home/user/OCR-Scanner/src")
import importlib
mob = importlib.import_module("doctr.models.classification.mobilenet.pytorch")
calls = []
def fake_load(model, url=None, *a, **k):
    calls.append(url); raise RuntimeError("blocked download")
mob.load_pretrained_params = fake_load
from ocr_scanner import orientation as O
try:
    O.load_orient("/nonexistent/orientation.pt")
except Exception as e:
    print("load_orient(missing) ->", type(e).__name__, e)
print("docTR asked to fetch:", calls)

import transformers
rec = []
class Stop(Exception): pass
def fake_fp(cls, name, *a, **k):
    rec.append((name, k)); raise Stop()
transformers.TrOCRProcessor.from_pretrained = classmethod(fake_fp)
from ocr_scanner.handwriting import HandwritingReader
empty = tempfile.mkdtemp()
try:
    HandwritingReader(model_root=empty)
except Stop:
    pass
print("HandwritingReader(model_root=<empty dir>) asks transformers for:", rec)
