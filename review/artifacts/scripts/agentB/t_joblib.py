import warnings, joblib, os, tempfile, pickle
R="/home/user/OCR-Scanner/src/ocr_scanner/weights/models/"
for f in ("scanner_real.joblib","scanner.joblib"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = joblib.load(R+f)
    print(f, type(m).__name__, sorted(m)[:10] if isinstance(m, dict) else "", "version", m.get("model_version"), "warnings:", [str(x.message)[:150] for x in w])
# Pickle in a model folder runs code on load (benign demo: the payload only prints)
class P:
    def __reduce__(self): return (print, ("PAYLOAD EXECUTED during joblib.load",))
d = tempfile.mkdtemp(); p = os.path.join(d, "scanner_real.joblib"); joblib.dump(P(), p)
from ocr_scanner.page import infer
print("load_model ->", infer.load_model(p))
