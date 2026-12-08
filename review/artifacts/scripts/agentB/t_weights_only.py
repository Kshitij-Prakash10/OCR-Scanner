import torch, glob, os, pickletools, zipfile
R="/home/user/OCR-Scanner/src/ocr_scanner/weights"
for p in sorted(glob.glob(R+"/**/*.pt", recursive=True)):
    try:
        torch.load(p, map_location="cpu", weights_only=True); print("weights_only=True OK ", os.path.relpath(p,R))
    except Exception as e:
        print("weights_only=True FAIL", os.path.relpath(p,R), type(e).__name__, str(e)[:120])
# joblib files: list the globals the pickle stream imports (what joblib.load will execute)
import joblib, io
for p in sorted(glob.glob(R+"/models/*.joblib")):
    data = open(p,"rb").read()
    print(os.path.relpath(p,R), "first bytes", data[:4], "compressed?", data[:2] in (b"\x78\x9c", b"\x1f\x8b"))
