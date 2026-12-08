"""Shared helpers for agent D's tests (metrics, invariant checks, result writing)."""
import json, math, os, re, time
import numpy as np
from rapidfuzz.distance import Levenshtein

DATA = "/home/user/testwork/data"
RES = "/home/user/testwork/results"
SAMPLES = "/home/user/OCR-Scanner/src/ocr_scanner/samples"

_PUNCT_SP = re.compile(r"\s+([,.;:!?)\]'\"])")
_PUNCT_SP2 = re.compile(r"([(\[\"])\s+")


def norm(t, punct=True):
    t = " ".join((t or "").split())
    if punct:  # IAM tokenises punctuation with spaces: "word , word" -> "word, word"
        t = _PUNCT_SP.sub(r"\1", t)
        t = _PUNCT_SP2.sub(r"\1", t)
        t = t.replace(" 's", "'s").replace(" n't", "n't")
    return t


def cer(ref, hyp):
    ref, hyp = ref or "", hyp or ""
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def wer(ref, hyp):
    r, h = (ref or "").split(), (hyp or "").split()
    if not r:
        return 0.0 if not h else 1.0
    return Levenshtein.distance(r, h) / len(r)


def word_recall(gt_words, hyp):
    """Order-free: share of ground-truth tokens found in the output (multiset)."""
    from collections import Counter
    h = Counter(w.strip(".,:;()").lower() for w in hyp.split())
    g = [w.strip(".,:;()").lower() for w in gt_words if w.strip(".,:;()")]
    hit = 0
    for w in g:
        if h[w] > 0:
            h[w] -= 1
            hit += 1
    return hit / len(g) if g else float("nan")


def _numpy_paths(o, path="$", out=None):
    out = [] if out is None else out
    if isinstance(o, (np.generic, np.ndarray)):
        out.append(f"{path}:{type(o).__name__}")
    elif isinstance(o, dict):
        for k, v in o.items():
            _numpy_paths(v, f"{path}.{k}", out)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            _numpy_paths(v, f"{path}[{i}]", out)
    elif isinstance(o, float) and not math.isfinite(o):
        out.append(f"{path}:nonfinite")
    return out


def check_invariants(r, tol=1.0):
    """README contract checks on a Scanner.run result. Returns a list of violation strings."""
    v = []
    lines, words = r.get("lines", []), r.get("words", [])
    W, H = r["page"]["width"], r["page"]["height"]
    if r["text"] != "\n".join(l["text"] for l in lines):
        v.append("text != join(lines.text)")
    if len(r.get("confidences", [])) != len(lines):
        v.append("len(confidences) != len(lines)")
    elif any(abs(a - l["confidence"]) > 1e-9 for a, l in zip(r["confidences"], lines)):
        v.append("confidences != lines.confidence")
    for i, l in enumerate(lines):
        c = l["confidence"]
        if not (0.0 <= c <= 1.0):
            v.append(f"line{i} confidence {c} out of [0,1]")
        if l["low_confidence"] != (c < 0.5):
            v.append(f"line{i} low_confidence {l['low_confidence']} vs conf {c}")
        if l.get("script") not in ("printed", "handwritten"):
            v.append(f"line{i} script {l.get('script')}")
        if not l["text"].strip():
            v.append(f"line{i} empty text kept")
        x0, y0, x1, y1 = l["box"]
        if not (-tol <= x0 <= x1 <= W + tol and -tol <= y0 <= y1 <= H + tol):
            v.append(f"line{i} box {l['box']} outside page {W}x{H}")
        for w in l["words"]:
            if not (0 <= w < len(words)):
                v.append(f"line{i} word index {w} out of range")
            elif words[w].get("line") != i:
                v.append(f"line{i} word {w} has line={words[w].get('line')}")
        if "handwriting_confidence" in l and not (0 <= l["handwriting_confidence"] <= 1):
            v.append(f"line{i} handwriting_confidence out of range")
        if not (0 <= l.get("handwritten_share", 0) <= 1):
            v.append(f"line{i} handwritten_share out of range")
    member = {w: i for i, l in enumerate(lines) for w in l["words"]}
    for j, w in enumerate(words):
        if w.get("line") is not None and member.get(j) != w["line"]:
            v.append(f"word{j} line={w['line']} but not in that line's words")
        if w.get("line") is None and j in member:
            v.append(f"word{j} line=None but listed in line {member[j]}")
        if not (0 <= w["confidence"] <= 1):
            v.append(f"word{j} confidence {w['confidence']}")
        if not (0 <= w.get("detection_score", 0) <= 1):
            v.append(f"word{j} detection_score {w.get('detection_score')}")
        x0, y0, x1, y1 = w["box"]
        if not (-tol <= x0 <= x1 <= W + tol and -tol <= y0 <= y1 <= H + tol):
            v.append(f"word{j} box {w['box']} outside page {W}x{H}")
    pre = r.get("preprocessing", {})
    if pre.get("quarter_turns") not in (0, 1, 2, 3):
        v.append(f"quarter_turns {pre.get('quarter_turns')}")
    np_paths = _numpy_paths({k: r[k] for k in r if k != "page_image"})
    if np_paths:
        v.append("numpy/nonfinite values: " + ", ".join(np_paths[:5]) + (f" (+{len(np_paths) - 5})" if len(np_paths) > 5 else ""))
    return v


def summary(r):
    return {"text": r["text"], "n_lines": len(r["lines"]), "n_words": len(r["words"]),
            "scripts": [l["script"] for l in r["lines"]],
            "confidences": [round(l["confidence"], 4) for l in r["lines"]],
            "confirm_numbers": [l["confirm_numbers"] for l in r["lines"]],
            "has_numbers": [l["has_numbers"] for l in r["lines"]],
            "hw_share": [l.get("handwritten_share") for l in r["lines"]],
            "preprocessing": r.get("preprocessing"), "page": r.get("page"),
            "scanner": {k: r["scanner"].get(k) for k in ("used", "reason", "page_found", "confidence")} if r.get("scanner") else None,
            "seconds": r.get("seconds")}


class Writer:
    def __init__(self, name):
        os.makedirs(RES, exist_ok=True)
        self.path = os.path.join(RES, name)
        self.f = open(self.path, "w")

    def write(self, rec):
        self.f.write(json.dumps(rec, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
        self.f.flush()


def load_scanner(**kw):
    import torch
    torch.set_num_threads(int(os.environ.get("AGENTD_THREADS", "2")))  # shared 4-CPU machine
    from ocr_scanner import Scanner
    t = time.perf_counter()
    s = Scanner(**kw)
    print(f"Scanner loaded in {time.perf_counter() - t:.1f}s", flush=True)
    return s


def run_timed(s, im):
    t = time.perf_counter()
    r = s.run(im)
    return r, time.perf_counter() - t
