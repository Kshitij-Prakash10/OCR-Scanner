"""Test group 1: handwriting (IAM lines, real handwritten photos, handwritten forms) and dose lines."""
import json, os, re, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rapidfuzz import fuzz
from common_d import DATA, RES, Writer, cer, wer, norm, check_invariants, summary, load_scanner, run_timed

s = load_scanner()
out = Writer("agentD_handwriting.jsonl")


def rec_line_info(r):
    return [{"text": l["text"], "script": l["script"], "conf": l["confidence"], "share": l["handwritten_share"],
             "confirm": l["confirm_numbers"], "has_num": l["has_numbers"], "hw_text": l.get("handwriting_text"),
             "printed_text": l.get("printed_text")} for l in r["lines"]]


# ---- 1a IAM lines (test split) ----
meta = json.load(open(os.path.join(DATA, "iam_line", "meta.json")))
for m in meta:
    im = Image.open(os.path.join(DATA, "iam_line", m["file"]))
    im.load()
    try:
        r, dt = run_timed(s, im)
    except Exception:
        out.write({"group": "iam", "file": m["file"], "error": traceback.format_exc()})
        continue
    hyp = " ".join(l["text"] for l in r["lines"])
    gt = m["gt"]
    rec = {"group": "iam", "file": m["file"], "row_idx": m["row_idx"], "gt": gt, "hyp": hyp,
           "cer_raw": cer(" ".join(gt.split()), " ".join(hyp.split())), "cer": cer(norm(gt), norm(hyp)),
           "wer": wer(norm(gt), norm(hyp)), "wall": dt, "lines": rec_line_info(r),
           "violations": check_invariants(r), **{k: v for k, v in summary(r).items() if k in ("preprocessing", "page", "scanner")}}
    out.write(rec)
    print("iam", m["file"], round(rec["cer"], 3), [l["script"] for l in r["lines"]], hyp[:70], flush=True)

# ---- 1b real handwritten photos (rawwerks, CC0) ----
meta = json.load(open(os.path.join(DATA, "rawwerks_hw", "meta.json")))
for m in meta:
    im0 = Image.open(os.path.join(DATA, "rawwerks_hw", m["file"]))
    im0 = ImageOps.exif_transpose(im0)
    im0.load()
    variants = [("as_is", im0)]
    if m["row_idx"] == 0:
        variants.append(("unmirrored", ImageOps.mirror(im0)))
    for vname, im in variants:
        try:
            r, dt = run_timed(s, im)
        except Exception:
            out.write({"group": "photo_hw", "file": m["file"], "variant": vname, "error": traceback.format_exc()})
            continue
        hyp = " ".join(l["text"] for l in r["lines"])
        gt = m["gt"]
        rec = {"group": "photo_hw", "file": m["file"], "variant": vname, "row_idx": m["row_idx"], "gt": gt, "hyp": hyp,
               "cer": cer(norm(gt, False).lower(), norm(hyp, False).lower()), "wer": wer(norm(gt, False).lower(), norm(hyp, False).lower()),
               "wall": dt, "lines": rec_line_info(r), "violations": check_invariants(r),
               **{k: v for k, v in summary(r).items() if k in ("preprocessing", "page", "scanner")}}
        out.write(rec)
        print("photo", m["file"], vname, round(rec["cer"], 3), hyp[:80], flush=True)

# ---- 1c handwritten form fields (ift/handwriting_forms): dates and ZIP codes ----
meta = json.load(open(os.path.join(DATA, "ift_hw_forms", "meta.json")))


def compact(t):
    return re.sub(r"[^0-9a-z]", "", t.lower())


for m in meta:
    im = Image.open(os.path.join(DATA, "ift_hw_forms", m["file"]))
    im.load()
    gt = json.loads(m["gt"])["gt_parse"]
    try:
        r, dt = run_timed(s, im)
    except Exception:
        out.write({"group": "forms", "file": m["file"], "error": traceback.format_exc()})
        continue
    fields = {}
    for k, val in gt.items():
        # best line by partial ratio on the compacted text
        best = max(range(len(r["lines"])), key=lambda i: fuzz.partial_ratio(compact(val), compact(r["lines"][i]["text"])), default=None)
        ln = r["lines"][best] if best is not None else None
        fields[k] = {"gt": val, "found_exact": compact(val) in compact(r["text"]),
                     "best_line": ln["text"] if ln else None, "partial_ratio": fuzz.partial_ratio(compact(val), compact(ln["text"])) if ln else 0,
                     "script": ln["script"] if ln else None, "confirm": ln["confirm_numbers"] if ln else None,
                     "has_num": ln["has_numbers"] if ln else None, "conf": ln["confidence"] if ln else None,
                     "hw_text": ln.get("handwriting_text") if ln else None, "share": ln["handwritten_share"] if ln else None}
    rec = {"group": "forms", "file": m["file"], "gt": gt, "text": r["text"], "fields": fields, "wall": dt,
           "lines": rec_line_info(r), "violations": check_invariants(r)}
    out.write(rec)
    print("form", m["file"], {k: (v["found_exact"], v["best_line"], v["script"], v["confirm"]) for k, v in fields.items()}, flush=True)

# ---- 1d synthesised dose lines: printed fonts vs handwriting-style fonts ----
FONTS = {"printed:DejaVuSans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "printed:LiberationSerif": "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "hand:Caveat": os.path.join(DATA, "fonts", "Caveat[wght].ttf"),
         "hand:IndieFlower": os.path.join(DATA, "fonts", "IndieFlower-Regular.ttf"),
         "hand:Kalam": os.path.join(DATA, "fonts", "Kalam-Regular.ttf"),
         "hand:ReenieBeanie": os.path.join(DATA, "fonts", "ReenieBeanie.ttf"),
         "hand:NothingYouCouldDo": os.path.join(DATA, "fonts", "NothingYouCouldDo-Regular.ttf")}
DOSES = ["Metformin 500 mg", "Amoxicillin 250mg 3x daily", "Vitamin D 1000 IU", "0.5 mg", "50 mcg",
         "Paracetamol 2.5 ml twice a day", "Take 1 tab at night", "Omeprazole mg", "Metformin SOO my", "50 mcq",
         "Aspirin 75 mg once daily", "Warfarin 2.5 mg"]
NUMS = re.compile(r"\d+(?:\.\d+)?")


def render(text, font_path, size=56, pad=40):
    f = ImageFont.truetype(font_path, size)
    x0, y0, x1, y1 = f.getbbox(text)
    im = Image.new("RGB", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), "white")
    ImageDraw.Draw(im).text((pad - x0, pad - y0), text, font=f, fill=(20, 20, 30))
    return im


os.makedirs(os.path.join(DATA, "synth_doses"), exist_ok=True)
for fname, fpath in FONTS.items():
    for text in DOSES:
        im = render(text, fpath)
        im.save(os.path.join(DATA, "synth_doses", f"{fname.replace(':', '_')}__{re.sub(r'[^A-Za-z0-9]+', '_', text)}.png"))
        try:
            r, dt = run_timed(s, im)
        except Exception:
            out.write({"group": "dose", "font": fname, "gt": text, "error": traceback.format_exc()})
            continue
        hyp = " ".join(l["text"] for l in r["lines"])
        any_hw = any(l["script"] == "handwritten" for l in r["lines"])
        routed = any("handwriting_text" in l for l in r["lines"])
        rec = {"group": "dose", "font": fname, "gt": text, "hyp": hyp, "cer": cer(text, hyp),
               "numbers_gt": NUMS.findall(text), "numbers_hyp": NUMS.findall(hyp),
               "numbers_exact": NUMS.findall(text) == NUMS.findall(hyp),
               "any_handwritten": any_hw, "routed": routed,
               "confirm_any": any(l["confirm_numbers"] for l in r["lines"]),
               "has_numbers_any": any(l["has_numbers"] for l in r["lines"]),
               "lines": rec_line_info(r), "violations": check_invariants(r), "wall": dt}
        out.write(rec)
        print("dose", fname, repr(text), "->", repr(hyp), "hw" if any_hw else "pr", "confirm", rec["confirm_any"], "has", rec["has_numbers_any"], flush=True)

# multi-line handwritten prescription page
for fname in ("hand:Caveat", "hand:Kalam"):
    f = ImageFont.truetype(FONTS[fname], 60)
    rx = ["Rx  12/03/2026", "Metformin 500 mg twice daily", "Amlodipine 5 mg once a day", "Vitamin D 1000 IU weekly",
          "Salbutamol 100 mcg 2 puffs", "Review in 2 weeks"]
    im = Image.new("RGB", (1400, 140 + 110 * len(rx)), (250, 250, 245))
    d = ImageDraw.Draw(im)
    for i, t in enumerate(rx):
        d.text((80, 70 + 110 * i), t, font=f, fill=(25, 25, 90))
    im.save(os.path.join(DATA, "synth_doses", f"page_{fname.split(':')[1]}.png"))
    r, dt = run_timed(s, im)
    gt = "\n".join(rx)
    rec = {"group": "dose_page", "font": fname, "gt": gt, "hyp": r["text"], "cer": cer(norm(gt, False), norm(r["text"].replace("\n", " "), False)),
           "lines": rec_line_info(r), "violations": check_invariants(r), "wall": dt,
           "preprocessing": r["preprocessing"]}
    out.write(rec)
    print("dose_page", fname, rec["cer"], [(l["text"], l["script"], l["confirm"]) for l in rec["lines"]], flush=True)

# ---- 1e the number rules on strings (common.line_confirm_numbers), README examples ----
from ocr_scanner import common
cases = [("Metformin 500 mg", "printed", False, True), ("Metformin 500 mg", "handwritten", True, True),
         ("Omeprazole mg", "printed", True, True), ("Metformin SOO my", "printed", True, False),
         ("50 mcq", "printed", True, True), ("1. Omeprazole 20 mg", "printed", False, True),
         ("Amlodipine 5 mg and Omeprazole mg", "printed", True, True), ("1. Omeprazole mg", "printed", True, True),
         ("Vitamin D 1000 IU", "printed", False, True), ("0.5 mg", "printed", False, True), ("50 mcg", "printed", False, True),
         ("Dr L Example", "printed", False, False), ("Mehta OD Clinic", "printed", False, False),
         ("meeting notes for tuesday", "handwritten", False, False)]
for text, script, exp_confirm, exp_has in cases:
    ln = {"text": text, "script": script}
    if script == "handwritten":
        ln["handwriting_text"] = text
    c = common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=common.FLAG_MISREAD_DIGITS)
    h = common.has_number_or_unit(text)
    out.write({"group": "rules", "text": text, "script": script, "confirm": c, "has": h, "exp_confirm": exp_confirm, "exp_has": exp_has})
    print("rule", text, script, c, h, "OK" if (c, h) == (exp_confirm, exp_has) else "MISMATCH", flush=True)
print("DONE")
