"""IAM lines again with the orientation stage switched off (Scanner.orient = None on the same instance), and
the same lines pasted onto a white A4-like page (a 'page' context for the orientation classifier)."""
import json, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from common_d import DATA, Writer, cer, wer, norm, check_invariants, load_scanner, run_timed

s = load_scanner()
out = Writer("agentD_iam_variants.jsonl")
meta = json.load(open(os.path.join(DATA, "iam_line", "meta.json")))
orient = s.orient
for variant in ("orientation_off", "on_page_orientation_on"):
    s.orient = None if variant == "orientation_off" else orient
    for m in meta:
        im = Image.open(os.path.join(DATA, "iam_line", m["file"])).convert("RGB")
        if variant.startswith("on_page"):
            page = Image.new("RGB", (max(1800, im.width + 200), 2400), (255, 255, 255))
            page.paste(im, (100, 400))
            im = page
        try:
            r, dt = run_timed(s, im)
        except Exception:
            out.write({"variant": variant, "file": m["file"], "error": traceback.format_exc()})
            continue
        hyp = " ".join(l["text"] for l in r["lines"])
        rec = {"variant": variant, "file": m["file"], "gt": m["gt"], "hyp": hyp, "cer": cer(norm(m["gt"]), norm(hyp)),
               "cer_raw": cer(" ".join(m["gt"].split()), " ".join(hyp.split())), "wer": wer(norm(m["gt"]), norm(hyp)),
               "scripts": [l["script"] for l in r["lines"]], "confs": [l["confidence"] for l in r["lines"]],
               "confirm": [l["confirm_numbers"] for l in r["lines"]], "preprocessing": r["preprocessing"], "wall": dt,
               "violations": check_invariants(r)}
        out.write(rec)
        print(variant, m["file"], round(rec["cer"], 3), r["preprocessing"]["quarter_turns"], rec["scripts"], hyp[:70], flush=True)
s.orient = orient
# single-line dose images: what does the orientation classifier say, and how do they read with orientation off?
import glob
import numpy as np
from ocr_scanner import orientation as O
from ocr_scanner.pipeline import to_rgb
for fn in sorted(glob.glob(os.path.join(DATA, "synth_doses", "*__*.png"))):
    im = Image.open(fn).convert("RGB")
    k, conf = O.predict_k(orient, np.asarray(to_rgb(im)))
    s.orient = None
    try:
        r, dt = run_timed(s, im)
    finally:
        s.orient = orient
    font, gt = os.path.basename(fn)[:-4].split("__")
    rec = {"variant": "dose_orientation_off", "file": os.path.basename(fn), "font": font, "predict_k": k, "predict_conf": conf,
           "would_turn": bool(k and conf >= 0.6), "hyp": r["text"].replace("\n", " "), "scripts": [l["script"] for l in r["lines"]],
           "confirm": [l["confirm_numbers"] for l in r["lines"]], "has_numbers": [l["has_numbers"] for l in r["lines"]],
           "routed": ["handwriting_text" in l for l in r["lines"]], "confs": [l["confidence"] for l in r["lines"]], "wall": dt,
           "violations": check_invariants(r)}
    out.write(rec)
    print("dose_off", rec["file"], k, round(conf, 3), repr(rec["hyp"]), rec["scripts"], rec["confirm"], flush=True)
print("DONE")
