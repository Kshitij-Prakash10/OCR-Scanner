"""Agent C: run ocr_scanner on the printed-text test images and score against ground truth.

usage: python -I evaluate.py VARIANT [ID_SUBSET_FILE]
VARIANT: v2 (Scanner()), v2_noscanner (Scanner(page_scanner=False)), v1 (OcrPipeline.load())
Appends one JSON object per image to /home/user/testwork/results/agentC_results.jsonl (skips done pairs).
"""
import collections
import glob
import json
import math
import os
import re
import resource
import sys
import time
import traceback

from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein

DATA = "/home/user/testwork/data"
DATASETS = ["funsd", "sroie", "cord", "doclaynet", "bundled"]
OUT = "/home/user/testwork/results/agentC_results.jsonl"
RAW = "/home/user/testwork/results/agentC_raw"


def load_gt():
    items = []
    for ds in DATASETS:
        for f in sorted(glob.glob(os.path.join(DATA, ds, "*.gt.json"))):
            items.append(json.load(open(f)))
    return items


# ----------------------------------------------------------------------------- metrics

def ws(s):
    return re.sub(r"\s+", " ", s).strip()


def cer(ref, hyp):
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))


def wer(ref_words, hyp_words):
    return Levenshtein.distance(ref_words, hyp_words) / max(1, len(ref_words))


def bow(ref_words, hyp_words):
    r, h = collections.Counter(ref_words), collections.Counter(hyp_words)
    inter = sum((r & h).values())
    return inter / max(1, sum(r.values())), inter / max(1, sum(h.values()))


def metrics(gt_lines, hyp_text):
    ref_raw = "\n".join(gt_lines)
    out = {}
    out["cer_raw"] = cer(ref_raw, hyp_text)  # no normalisation (line breaks matter)
    ref_s, hyp_s = ws(ref_raw), ws(hyp_text)
    out["cer"] = cer(ref_s, hyp_s)  # whitespace collapsed, case-sensitive
    out["cer_relaxed"] = cer(ref_s.lower(), hyp_s.lower())  # + lower case
    rw, hw = ref_s.split(), hyp_s.split()
    out["wer"] = wer(rw, hw)
    rwl, hwl = [w.lower() for w in rw], [w.lower() for w in hw]
    out["wer_relaxed"] = wer(rwl, hwl)
    # order-free CER: words sorted alphabetically, so reading order does not matter
    out["cer_orderfree"] = cer(" ".join(sorted(rwl)), " ".join(sorted(hwl)))
    out["bow_recall"], out["bow_precision"] = bow(rw, hw)
    out["bow_recall_relaxed"], out["bow_precision_relaxed"] = bow(rwl, hwl)
    # relaxed + punctuation stripped from word edges
    strip = lambda ws_: [t for t in (w.strip(".,;:!?()[]\"'*-") for w in ws_) if t]
    out["bow_recall_nopunct"], out["bow_precision_nopunct"] = bow(strip(rwl), strip(hwl))
    out["ref_chars"], out["hyp_chars"] = len(ref_s), len(hyp_s)
    out["ref_words"], out["hyp_words"] = len(rw), len(hw)
    out["ref_lines"] = len(gt_lines)
    return out


# ----------------------------------------------------------------------------- invariants

def num_ok(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_invariants(r, variant, src_size):
    """Return (violations, notes). violations: README contract broken; notes: informative."""
    V, N = [], []
    lines, words = r.get("lines", []), r.get("words", [])
    try:
        json.dumps(r, allow_nan=False)
    except Exception as e:  # noqa
        V.append(f"result is not strict-JSON serialisable: {e}")
    if r.get("text") != "\n".join(ln["text"] for ln in lines):
        V.append("text != '\\n'.join(line texts)")
    if variant.startswith("v2"):
        confs = r.get("confidences")
        if confs is None or len(confs) != len(lines):
            V.append(f"len(confidences)={None if confs is None else len(confs)} != len(lines)={len(lines)}")
        elif any(c != ln["confidence"] for c, ln in zip(confs, lines)):
            V.append("confidences[i] != lines[i].confidence")
    page = r.get("page", {})
    W, H = page.get("width"), page.get("height")
    if not (isinstance(W, int) and isinstance(H, int) and W > 0 and H > 0):
        V.append(f"bad page size {W}x{H}")
        W = H = None
    tol = 0.51
    seen = {}
    for i, ln in enumerate(lines):
        c = ln.get("confidence")
        if not num_ok(c) or not 0 <= c <= 1:
            V.append(f"line {i} confidence out of [0,1]: {c}")
        if variant.startswith("v2"):
            for key in ("low_confidence", "script", "confirm_numbers", "has_numbers", "handwritten_share"):
                if key not in ln:
                    V.append(f"line {i} missing {key}")
            if "low_confidence" in ln and num_ok(c) and ln["low_confidence"] != (c < 0.5):
                V.append(f"line {i} low_confidence={ln['low_confidence']} but confidence={c}")
            if ln.get("script") not in ("printed", "handwritten"):
                V.append(f"line {i} script={ln.get('script')}")
            hs = ln.get("handwritten_share")
            if hs is not None and (not num_ok(hs) or not 0 <= hs <= 1):
                V.append(f"line {i} handwritten_share out of range: {hs}")
            for b in ("low_confidence", "confirm_numbers", "has_numbers"):
                if b in ln and not isinstance(ln[b], bool):
                    V.append(f"line {i} {b} not bool")
            if ln.get("script") == "handwritten" and "printed_text" not in ln:
                V.append(f"line {i} handwritten without printed_text")
            if "handwriting_text" in ln and not num_ok(ln.get("handwriting_confidence")):
                V.append(f"line {i} handwriting_text without numeric handwriting_confidence")
        if not ln.get("text", "").strip():
            V.append(f"line {i} has empty text")
        b = ln.get("box")
        if not (isinstance(b, list) and len(b) == 4 and all(num_ok(v) for v in b)):
            V.append(f"line {i} bad box {b}")
        else:
            if b[0] > b[2] or b[1] > b[3]:
                V.append(f"line {i} box inverted {b}")
            if W and (b[0] < -tol or b[1] < -tol or b[2] > W + tol or b[3] > H + tol):
                V.append(f"line {i} box {b} outside page {W}x{H}")
        widx = ln.get("words", [])
        if not widx:
            V.append(f"line {i} has no words")
        for w in widx:
            if not (isinstance(w, int) and 0 <= w < len(words)):
                V.append(f"line {i} word index {w} out of range")
                continue
            if w in seen:
                V.append(f"word {w} in lines {seen[w]} and {i}")
            seen[w] = i
            if words[w].get("line") != i:
                V.append(f"line {i} lists word {w} but words[{w}].line={words[w].get('line')}")
            wb = words[w].get("box")
            if isinstance(b, list) and isinstance(wb, list) and len(wb) == 4:
                if wb[0] < b[0] - 1 or wb[1] < b[1] - 1 or wb[2] > b[2] + 1 or wb[3] > b[3] + 1:
                    N.append(f"word {w} box {wb} not inside its line {i} box {b}")
        if ln.get("script", "printed") == "printed" and widx and all(isinstance(w, int) and 0 <= w < len(words) for w in widx):
            joined = " ".join(words[w]["text"] for w in widx)
            if joined != ln["text"]:
                N.append(f"printed line {i} text {ln['text']!r} != joined word texts {joined!r}")
    SW, SH = src_size
    for j, w in enumerate(words):
        li = w.get("line", "MISSING")
        if li == "MISSING":
            V.append(f"word {j} has no 'line' key")
        elif li is not None:
            if not (isinstance(li, int) and 0 <= li < len(lines)):
                V.append(f"word {j}.line={li} out of range")
            elif j not in lines[li]["words"]:
                V.append(f"word {j}.line={li} but line {li} does not contain {j}")
        else:
            N.append(f"word {j} has line=None (text {w.get('text')!r})")
        for k in ("confidence", "detection_score"):
            v = w.get(k)
            if not num_ok(v) or not 0 <= v <= 1:
                V.append(f"word {j} {k} out of [0,1]: {v}")
        b = w.get("box")
        if not (isinstance(b, list) and len(b) == 4 and all(num_ok(v) for v in b)):
            V.append(f"word {j} bad box {b}")
        else:
            if b[0] > b[2] or b[1] > b[3]:
                V.append(f"word {j} box inverted {b}")
            if W and (b[0] < -tol or b[1] < -tol or b[2] > W + tol or b[3] > H + tol):
                V.append(f"word {j} box {b} outside page {W}x{H}")
        q = w.get("source_quad")
        if not (isinstance(q, list) and len(q) == 4):
            V.append(f"word {j} bad source_quad")
        else:
            # source_quad is in input pixels, but after the upright turn (README: page that was read)
            pre = r.get("preprocessing", {})
            qt = pre.get("quarter_turns", 0) if isinstance(pre, dict) else 0
            sw, sh = (SH, SW) if qt in (1, 3) else (SW, SH)
            if any(p[0] < -2 or p[1] < -2 or p[0] > sw + 2 or p[1] > sh + 2 for p in q):
                N.append(f"word {j} source_quad {q} outside the (turned) input image {sw}x{sh}")
    if variant.startswith("v2"):
        pre = r.get("preprocessing", {})
        for k in ("quarter_turns", "orientation_confidence", "deskew_degrees", "flip_check"):
            if k not in pre:
                V.append(f"preprocessing missing {k}")
        if pre.get("quarter_turns") not in (0, 1, 2, 3):
            V.append(f"quarter_turns={pre.get('quarter_turns')}")
        for k in ("used", "reason", "page_found", "confidence", "corners"):
            if k not in r.get("scanner", {}):
                V.append(f"scanner missing {k}")
        for k in ("models", "seconds", "page"):
            if k not in r:
                V.append(f"result missing {k}")
        if "is_scanner_crop" not in page:
            V.append("page missing is_scanner_crop")
        elif page["is_scanner_crop"] != r.get("scanner", {}).get("used"):
            V.append(f"page.is_scanner_crop={page['is_scanner_crop']} != scanner.used={r.get('scanner', {}).get('used')}")
        # page aspect vs input when no crop and no deskew
        if W and not page.get("is_scanner_crop") and not pre.get("deskew_degrees"):
            sw, sh = (SH, SW) if pre.get("quarter_turns") in (1, 3) else (SW, SH)
            if abs(W / H - sw / sh) > 0.02 * (sw / sh):
                N.append(f"page {W}x{H} aspect differs from input {sw}x{sh} without crop")
    return V, N


# ----------------------------------------------------------------------------- main

def rescore():
    """Recompute the metrics of every record from its saved raw result and the current ground truth."""
    gts = {g["id"]: g for g in load_gt()}
    out = []
    for line in open(OUT):
        rec = json.loads(line)
        if "error" not in rec:
            g = gts[rec["id"]]
            r = json.load(open(os.path.join(RAW, rec["variant"], rec["id"] + ".json")))
            rec["gt_text"] = "\n".join(g["gt_lines"])
            rec.update(metrics(g["gt_lines"], r["text"]))
        out.append(rec)
    with open(OUT, "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    print("rescored", len(out))


def main():
    variant = sys.argv[1]
    if variant == "rescore":
        return rescore()
    subset = None
    if len(sys.argv) > 2:
        subset = set(open(sys.argv[2]).read().split())
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            d = json.loads(line)
            done.add((d["variant"], d["id"]))
    os.makedirs(os.path.join(RAW, variant), exist_ok=True)
    import torch
    if os.environ.get("AGENTC_THREADS"):
        torch.set_num_threads(int(os.environ["AGENTC_THREADS"]))
    t0 = time.perf_counter()
    if variant == "v2":
        from ocr_scanner import Scanner
        model = Scanner()
    elif variant == "v2_noscanner":
        from ocr_scanner import Scanner
        model = Scanner(page_scanner=False)
    elif variant == "v1":
        from ocr_scanner import OcrPipeline
        model = OcrPipeline.load()
    else:
        raise SystemExit("unknown variant")
    load_s = time.perf_counter() - t0
    print(f"[{variant}] models loaded in {load_s:.1f}s; torch threads={torch.get_num_threads()}", flush=True)
    for g in load_gt():
        if subset is not None and g["id"] not in subset:
            continue
        if (variant, g["id"]) in done:
            continue
        rec = {"variant": variant, "id": g["id"], "dataset": g["dataset"], "image": g["image"],
               "source": g.get("source"), "load_seconds": round(load_s, 2)}
        try:
            im = Image.open(g["image"])
            im = ImageOps.exif_transpose(im)
            im.load()
            rec["input_size"] = list(im.size)
            t = time.perf_counter()
            r = model.run(im)
            rec["runtime_s"] = round(time.perf_counter() - t, 3)
            rec["reported_seconds"] = r.get("seconds")
            confs = [ln["confidence"] for ln in r["lines"]]
            rec.update(n_lines=len(r["lines"]), n_words=len(r["words"]),
                       n_words_in_lines=sum(len(ln["words"]) for ln in r["lines"]),
                       mean_line_conf=(sum(confs) / len(confs)) if confs else None,
                       mean_word_conf=(sum(w["confidence"] for w in r["words"]) / len(r["words"])) if r["words"] else None,
                       n_low_conf=sum(1 for ln in r["lines"] if ln.get("low_confidence")),
                       n_handwritten=sum(1 for ln in r["lines"] if ln.get("script") == "handwritten"),
                       n_confirm_numbers=sum(1 for ln in r["lines"] if ln.get("confirm_numbers")),
                       page=r.get("page"), preprocessing=r.get("preprocessing"),
                       scanner={k: v for k, v in r.get("scanner", {}).items() if k != "corners"},
                       text=r["text"], gt_text="\n".join(g["gt_lines"]))
            rec.update(metrics(g["gt_lines"], r["text"]))
            V, N = check_invariants(r, variant, im.size)
            rec["violations"], rec["notes_count"], rec["notes_sample"] = V, len(N), N[:10]
            json.dump(r, open(os.path.join(RAW, variant, g["id"] + ".json"), "w"))
        except Exception as e:  # noqa
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
        rec["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{variant}] {g['id']}: {rec.get('runtime_s')}s lines={rec.get('n_lines')} "
              f"cer={rec.get('cer_relaxed', float('nan')):.3f} wer={rec.get('wer_relaxed', float('nan')):.3f} "
              f"bowR={rec.get('bow_recall_relaxed', float('nan')):.3f} viol={len(rec.get('violations', []))} "
              f"{rec.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
