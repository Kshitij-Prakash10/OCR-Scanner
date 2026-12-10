"""Shared pieces of the OCR pipeline: where the model files are, reading order, and the numbers-and-units
rules behind the "check the numbers" flags.

Boxes are [x0, y0, x1, y1] in pixels.
"""
from __future__ import annotations

import os
import re

import numpy as np

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(PACKAGE_DIR, "weights")  # the bundled model files (weights/MANIFEST.json)
ROOT = WEIGHTS_DIR  # the folder laid out like the original repository (models/, checkpoints/)
SEGMENT_GAP = 2.0  # a horizontal gap wider than this many line heights splits a line into segments
# Where the model files are: a folder with the layout of weights/ (models/ocr/, models/doctr/,
# models/scanner*.joblib, checkpoints/; see model_files). The bundled weights/ folder unless the
# environment variable OCR_MODEL_ROOT names another one (read once, at import); Scanner(model_root=...)
# and OcrPipeline.load(model_root=...) take one per call.
MODEL_ROOT_ENV = "OCR_MODEL_ROOT"
MODEL_ROOT = os.path.abspath(os.environ.get(MODEL_ROOT_ENV) or WEIGHTS_DIR)
CKPT_DIR = os.path.join(MODEL_ROOT, "checkpoints")  # orientation, routing and handwriting checkpoints
# Fine-tuned weights (models.py loads them; api.py checks for them without importing torch).
MODEL_DIR = os.path.join(MODEL_ROOT, "models", "ocr")
DET_CKPT = os.path.join(MODEL_DIR, "det_fast_base_ft.pt")  # not shipped: the pretrained detector is used
REC_CKPT = os.path.join(MODEL_DIR, "rec_crnn_mobilenet_v3_large_ft.pt")
# docTR's pretrained weights, bundled so that nothing is downloaded (models.py loads them from here,
# never from docTR's cache).
DOCTR_DIR = os.path.join(MODEL_ROOT, "models", "doctr")
DET_PRETRAINED = os.path.join(DOCTR_DIR, "fast_base-688a8b34.pt")
REC_PRETRAINED = os.path.join(DOCTR_DIR, "crnn_mobilenet_v3_large_pt-f5259ec2.pt")


def model_files(model_root: str | None = None) -> dict[str, str]:
    """Path of every model file the OCR stages look for under model_root (default MODEL_ROOT).

    detector / recogniser: fine-tuned docTR checkpoints (optional: a missing one means docTR's pretrained
    weights, detector_pretrained / recogniser_pretrained); orientation, scriptclf (printed / handwritten
    routing), handwriting (a Hugging Face model folder): the v2 checkpoints; scanner_real,
    scanner_synthetic: the page scanner's models. Nothing is checked or loaded here."""
    root = os.path.abspath(model_root) if model_root else MODEL_ROOT
    ocr_dir, ckpt = os.path.join(root, "models", "ocr"), os.path.join(root, "checkpoints")
    doctr = os.path.join(root, "models", "doctr")
    return {"detector": os.path.join(ocr_dir, os.path.basename(DET_CKPT)),
            "recogniser": os.path.join(ocr_dir, os.path.basename(REC_CKPT)),
            "detector_pretrained": os.path.join(doctr, os.path.basename(DET_PRETRAINED)),
            "recogniser_pretrained": os.path.join(doctr, os.path.basename(REC_PRETRAINED)),
            "orientation": os.path.join(ckpt, "orientation_v1", "orientation.pt"),
            "scriptclf": os.path.join(ckpt, "scriptclf_v1", "scriptclf.pt"),
            "handwriting": os.path.join(ckpt, "handwriting_v1"),
            "scanner_real": os.path.join(root, "models", "scanner_real.joblib"),
            "scanner_synthetic": os.path.join(root, "models", "scanner.joblib")}


# ---------------------------------------------------------------- reading order

def estimate_line_slope(boxes: np.ndarray) -> float:
    """Dominant baseline slope dy/dx from nearby horizontally adjacent word pairs, or 0.0 when weak.

    Requires at least 3 consistent word pairs whose horizontal gap is within 6 line heights, vertical
    overlap is at least 0.25 of the shorter box, and slopes agree tightly around a non-trivial tilt.
    Ambiguous 4-box layouts or random scatter without consistent text-height support fall back to 0.0."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    n = len(boxes)
    if n < 4:
        return 0.0
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    w = boxes[:, 2] - boxes[:, 0]
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
    if float(np.percentile(h, 90)) > 6.0 * max(float(np.percentile(h, 10)), 1e-6):
        return 0.0
    med_h = float(np.median(h))
    order = np.argsort(cx, kind="stable")
    slopes: list[float] = []
    pair_wh: list[float] = []
    for pos_i in range(n):
        i = int(order[pos_i])
        if w[i] < 0.35 * h[i]:
            continue
        best_j = -1
        best_gap = np.inf
        for pos_j in range(pos_i + 1, n):
            j = int(order[pos_j])
            if w[j] < 0.35 * h[j]:
                continue
            gap = boxes[j, 0] - boxes[i, 2]
            if gap < -0.25 * min(h[i], h[j]):
                continue
            if gap > 6.0 * max(h[i], h[j]):
                if gap > 6.0 * max(h[i], med_h):
                    break
                continue
            if min(h[i], h[j]) < 0.50 * max(h[i], h[j]):
                continue
            ov = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            if ov < 0.12 * min(h[i], h[j]):
                continue
            dx = cx[j] - cx[i]
            if dx <= 0.40 * min(h[i], h[j]):
                continue
            s_ij = (cy[j] - cy[i]) / dx
            if abs(s_ij) > 0.30:  # ~16.7 deg cap for residual row tilt
                continue
            if gap < best_gap:
                best_gap = gap
                best_j = j
        if best_j >= 0:
            slopes.append(float((cy[best_j] - cy[i]) / (cx[best_j] - cx[i])))
            pair_wh.append(float(max(w[i] / h[i], w[best_j] / h[best_j])))
    if len(slopes) < 3 or float(np.median(pair_wh)) < 1.15:
        return 0.0
    arr = np.asarray(slopes, float)
    med = float(np.median(arr))
    if abs(med) < 0.008:  # < ~0.46 deg: flat enough for standard horizontal bands
        return 0.0
    mad = float(np.median(np.abs(arr - med)))
    tol = max(0.042, 0.45 * abs(med))
    inliers = np.abs(arr - med) <= tol
    same_sign = (arr * med) > 0
    if int(inliers.sum()) < 3 or float(inliers.mean()) < 0.55 or float(same_sign.mean()) < 0.70 or mad > 0.042:
        return 0.0
    return float(np.median(arr[inliers]))


def _attach_small_orphans(lines: list[list[int]], boxes: np.ndarray, y0p: np.ndarray, y1p: np.ndarray) -> list[list[int]]:
    """Second assignment pass for detached superscripts ('10 mg/m 2', '37 ° C') and opening quotes ('“ Take')
    that sorted above their host line's words and formed a 1-box orphan line."""
    if len(lines) < 2:
        return lines
    hs = boxes[:, 3] - boxes[:, 1]
    ws = boxes[:, 2] - boxes[:, 0]
    merged: dict[int, int] = {}
    for li, ln in enumerate(lines):
        if len(ln) != 1:
            continue
        idx = ln[0]
        h_s, w_s = hs[idx], ws[idx]
        best_hj = -1
        best_dist = np.inf
        for hj, hln in enumerate(lines):
            if hj == li or hj in merged:
                continue
            h_host = float(np.median(hs[hln]))
            w_host_med = float(np.median(ws[hln]))
            if h_s > 0.58 * h_host or w_s > 0.72 * h_host or w_s >= w_host_med or w_host_med < 0.85 * h_host:
                continue
            if len(hln) >= 2:
                if float(hs[hln].max()) > 1.65 * max(float(hs[hln].min()), 1e-6):
                    continue
                if any(boxes[b, 0] < boxes[a, 2] - 0.2 * h_host for a, b in zip(hln, hln[1:])):
                    continue
            elif ws[hln[0]] < 1.2 * h_host:
                continue
            if any(min(boxes[w, 2], boxes[idx, 2]) - max(boxes[w, 0], boxes[idx, 0]) > 0.25 * w_s for w in hln):
                continue
            htop = float(np.median(y0p[hln]))
            hbot = float(np.median(y1p[hln]))
            ov = min(hbot, y1p[idx]) - max(htop, y0p[idx])
            above = htop - y0p[idx]
            cy_s = (y0p[idx] + y1p[idx]) / 2.0
            if not (ov >= 0.15 * h_s and -0.15 * h_host <= above <= 0.45 * h_host and cy_s <= hbot):
                continue
            hx0, hx1 = boxes[hln, 0], boxes[hln, 2]
            gaps = np.maximum(0.0, np.maximum(hx0 - boxes[idx, 2], boxes[idx, 0] - hx1))
            min_gap = float(gaps.min())
            if min_gap <= 0.70 * h_host and min_gap < best_dist:
                best_dist = min_gap
                best_hj = hj
        if best_hj >= 0:
            merged[li] = best_hj
    if not merged:
        return lines
    out = [list(ln) for ln in lines]
    for s_i, d_j in merged.items():
        out[d_j].extend(out[s_i])
        out[s_i] = []
    kept = [sorted(ln, key=lambda j: boxes[j, 0]) for ln in out if ln]
    order = np.argsort([np.median((y0p[ln] + y1p[ln]) / 2.0) for ln in kept], kind="stable")
    return [kept[int(k)] for k in order]


def _group_single_block(boxes: np.ndarray, split_gap: float | None = None) -> list[list[int]]:
    if len(boxes) == 0:
        return []
    slope = estimate_line_slope(boxes)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cx_origin = float(np.median(cx))
    shift = slope * (cx - cx_origin)
    y0p = boxes[:, 1] - shift
    y1p = boxes[:, 3] - shift
    cyp = (y0p + y1p) / 2.0
    lines: list[list[int]] = []
    tops: list[float] = []
    bots: list[float] = []
    for i in np.argsort(cyp, kind="stable"):
        k = -1
        if lines:
            t, b = np.asarray(tops), np.asarray(bots)
            y0, y1 = y0p[i], y1p[i]
            ok = (b >= y0) & (t <= cyp[i]) & (cyp[i] <= b) & (np.minimum(b, y1) - np.maximum(t, y0) >= 0.4 * (y1 - y0))
            hits = np.flatnonzero(ok)
            k = int(hits[-1]) if len(hits) else -1
        if k >= 0:
            lines[k].append(int(i))
            tops[k] = float(np.median(y0p[lines[k]]))
            bots[k] = float(np.median(y1p[lines[k]]))
        else:
            lines.append([int(i)])
            tops.append(float(y0p[i]))
            bots.append(float(y1p[i]))
    order = np.argsort([np.median((y0p[ln] + y1p[ln]) / 2.0) for ln in lines], kind="stable")
    out = [sorted(lines[int(k)], key=lambda j: boxes[j, 0]) for k in order]
    out = _attach_small_orphans(out, boxes, y0p, y1p)
    if split_gap is not None:
        out = [seg for ln in out for seg in split_segments(ln, boxes, split_gap)]
    return out


def _detect_prose_columns(boxes: np.ndarray, min_rows: int = 4) -> list[tuple[float, float]]:
    """Persistent vertical whitespace gutter separating multi-word prose columns (opt-in columns=True).
    Receipt right-hand single-token price columns stay row-first (right multi-word share < 0.6)."""
    if len(boxes) < min_rows * 2:
        return []
    x_min, x_max = float(boxes[:, 0].min()), float(boxes[:, 2].max())
    W = x_max - x_min
    h_med = float(np.median(boxes[:, 3] - boxes[:, 1]))
    if W < 8.0 * max(h_med, 1e-6):
        return []
    xs = np.linspace(x_min + 0.22 * W, x_max - 0.22 * W, 200)
    crossings = ((boxes[:, 0:1] < xs[None, :]) & (boxes[:, 2:3] > xs[None, :])).sum(axis=0)
    empty = np.flatnonzero(crossings == 0)
    if len(empty) == 0:
        return []
    runs = np.split(empty, np.where(np.diff(empty) > 1)[0] + 1)
    best = max(runs, key=len)
    g0, g1 = float(xs[best[0]]), float(xs[best[-1]])
    if g1 - g0 < 1.5 * h_med:
        return []
    g_mid = (g0 + g1) / 2.0
    left = boxes[:, 2] <= g_mid + 0.1 * (g1 - g0)
    right = boxes[:, 0] >= g_mid - 0.1 * (g1 - g0)
    if not left.any() or not right.any():
        return []
    left_lines = _group_single_block(boxes[left])
    right_lines = _group_single_block(boxes[right])
    if len(left_lines) < min_rows or len(right_lines) < min_rows:
        return []
    right_multi = sum(1 for ln in right_lines if len(ln) >= 2) / len(right_lines)
    if right_multi < 0.6:
        return []
    return [(x_min - 1.0, g_mid), (g_mid, x_max + 1.0)]


def group_lines(boxes: np.ndarray, split_gap: float | None = None, *, columns: bool = False) -> list[list[int]]:
    """Group boxes into text lines, top to bottom, each line left to right. Returns lists of indices.

    Projects vertical coordinates onto the dominant baseline slope when nearby word pairs consistently
    support a tilted baseline (falling back to flat horizontal bands otherwise), then attaches tiny
    detached superscripts or opening quotes with overlap evidence. Original boxes and indices are kept.

    split_gap (off by default): split each line where the horizontal gap exceeds split_gap x line height.
    columns (off by default): segment two-column prose along a persistent vertical whitespace gutter
    (reading left column before right column) while keeping single-token receipt price columns row-first."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) == 0:
        return []
    if columns:
        cols = _detect_prose_columns(boxes)
        if cols:
            cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
            used = np.zeros(len(boxes), dtype=bool)
            out: list[list[int]] = []
            for x0, x1 in cols:
                sel = np.flatnonzero((~used) & (cx >= x0) & (cx < x1))
                if len(sel):
                    used[sel] = True
                    out.extend([[int(sel[k]) for k in ln] for ln in _group_single_block(boxes[sel], split_gap)])
            rem = np.flatnonzero(~used)
            if len(rem):
                out.extend([[int(rem[k]) for k in ln] for ln in _group_single_block(boxes[rem], split_gap)])
            return out
    return _group_single_block(boxes, split_gap=split_gap)


def split_segments(line: list[int], boxes: np.ndarray, gap: float = SEGMENT_GAP) -> list[list[int]]:
    """Split one line (indices, left to right) where the horizontal gap exceeds gap x the line height."""
    boxes = np.asarray(boxes, float)
    h = float(np.median(boxes[line][:, 3] - boxes[line][:, 1]))
    out = [[line[0]]]
    for a, b in zip(line, line[1:]):
        if boxes[b, 0] - boxes[a, 2] > gap * h:
            out.append([])
        out[-1].append(b)
    return out


def union(boxes: np.ndarray) -> list[float]:
    b = np.asarray(boxes, float).reshape(-1, 4)
    return [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())]


def page_text(texts: list[str], boxes: np.ndarray, *, columns: bool = False) -> str:
    """Plain text in reading order: one text line per output line, items separated by a space."""
    return "\n".join(" ".join(texts[i] for i in ln) for ln in group_lines(boxes, columns=columns))



def drop_empty_lines(lines: list[dict], words: list[dict]) -> list[dict]:
    """The lines whose text is not empty. Each word's "line" is renumbered to the line's new place, and set
    to None for a word of a dropped line (its box stays in `words`, so the lines' word indices stay valid)."""
    kept = [i for i, ln in enumerate(lines) if (ln.get("text") or "").strip()]
    new_place = {old: new for new, old in enumerate(kept)}
    for w in words:
        if w.get("line") is not None:
            w["line"] = new_place.get(w["line"])
    return [lines[i] for i in kept]


# ---------------------------------------------------------------- numbers and units

# Dose and measurement units, lower case. Many of them are also words, initials or abbreviations
# ("Dr L Example", "BD Diagnostics", "Department of Mol Biology", "Tab Pharmacy"), so a unit counts only
# when it is written next to a number (or next to what a reader makes of one, see _NUMBER_LIKE), or when
# it is spelt in its usual case (_USUAL_SPELLING; mL and mg, but not ML or MG). The short ones that
# collide with ordinary words or initials in every case (l, g, mol, iu, unit(s)) count only next to a number.
_UNIT_WORDS = frozenset((
    "mcg", "µg", "ug", "mg", "g", "kg", "ml", "l", "dl", "mmol", "mol", "miu", "iu", "unit", "units",
    "tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "puff", "puffs", "drop", "drops",
    "mmhg", "bpm", "od", "bd", "tds", "qds", "prn", "nocte", "mane"))
_USUAL_SPELLING = frozenset((
    "mcg", "µg", "ug", "mg", "kg", "ml", "mL", "dl", "dL", "mmol", "mIU", "mmHg", "bpm",
    "tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "puff", "puffs", "drop", "drops",
    "od", "bd", "tds", "qds", "prn", "nocte", "mane"))
# A number, or a number whose digits a reader turned into look-alike letters (O/o for 0, S for 5, Z for 2,
# I/l/| for 1, B for 8: "Z.S", "SOO", "lO", "O"), or a number word.
_NUMBER_LIKE = re.compile(r"[0-9OoSZIlB|]+(?:[.,][0-9OoSZIlB|]+)*")
_NUMBER_WORDS = frozenset(("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "half"))
_EDGE_PUNCT = "()[]{}:;,.\"'"


_NORM_TRANS = str.maketrans({"\u03bc": "\u00b5", "\u2212": "\u2013", "\u2014": "\u2013"})
_UPPER_DOSE_UNITS = frozenset(("MCG", "\u00b5G", "UG", "MG", "KG", "ML", "DL", "MMOL", "MIU", "IU", "MMHG", "BPM"))
_TITLE_PREFIXES = frozenset(("dr", "mr", "mrs", "ms", "prof", "name", "initials", "patient"))


def _parts(text: str) -> list[str]:
    """Whitespace-separated tokens without edge punctuation, compound units split at "/" (mmol/L)."""
    out = []
    for chunk in (text or "").translate(_NORM_TRANS).split():
        out.extend(p for p in chunk.strip(_EDGE_PUNCT).split("/") if p)
    return out


def _word_like(part: str) -> bool:
    """A capitalised word ("Bo", "So"): an initial capital, then lower-case letters with a vowel among them.
    The only lower-case look-alikes are o (0) and l (1), so a name-shaped token of look-alikes needs an "o"
    to be a word; "Il", "Sl", "Bl", "Ill" (11, 51, 81, 111) have no vowel and stay misread numbers."""
    return (len(part) > 1 and part.isalpha() and part[0].isupper() and part[1:].islower()
            and any(ch in "aeiouy" for ch in part[1:]))


def _contextual_upper_unit(parts: list[str], i: int) -> bool:
    """An uppercase multi-letter dose unit ("Heparin IU", "METFORMIN MG") after a medicine or analyte word,
    not line-initial ("IU Health partner clinic", "ML Sample") and not followed by a title-case proper noun."""
    part = parts[i]
    if i <= 0 or part not in _UPPER_DOSE_UNITS:
        return False
    if parts[i - 1].lower() in _TITLE_PREFIXES:
        return False
    if not any(len(p) >= 3 and p.isalpha() and p.lower() not in _TITLE_PREFIXES for p in parts[:i]):
        return False
    if i + 1 < len(parts):
        nxt = parts[i + 1]
        if _word_like(nxt) and nxt.lower() not in _UNIT_WORDS and nxt.lower() not in _TAKES_NUMBER:
            return False
    return True


def _before_dose_unit(nxt: str | None) -> bool:
    """The next token is a dose or count unit written in lower case or its usual spelling ("units", "mg",
    "tabs"), not a capitalised name ("Bo Tab") and not a frequency word."""
    return bool(nxt) and nxt.isalpha() and nxt.lower() in _UNIT_WORDS and nxt.lower() not in _FREQUENCY_WORDS \
        and (nxt.islower() or nxt in _USUAL_SPELLING)


# Finite verbs and auxiliaries that continue a sentence: a line that starts "So units were ...", "So
# tablets are ..." is prose. Anything else after the unit ("So units given", "So units subcutaneously",
# "Io units at night") keeps the line-start look-alike a misread number (the safe direction).
_SENTENCE_VERBS = frozenset((
    "is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had", "having", "do", "does",
    "did", "will", "would", "shall", "should", "must", "can", "could", "may", "might", "need", "needs",
    "needed", "remain", "remains", "remained", "seem", "seems", "seemed", "appear", "appears", "appeared",
    "look", "looks", "looked", "become", "became", "get", "gets", "got"))


def _sentence_start(parts: list[str], i: int) -> bool:
    """parts[i] starts the line and the word after the unit that follows it is a finite verb or auxiliary
    (_SENTENCE_VERBS): a capitalised word there is the first word of a sentence ("So units were checked
    twice"), not a misread number. Any other word ("So units given", "So units subcutaneously") leaves it
    a number."""
    if i != 0 or i + 2 >= len(parts):
        return False
    return parts[i + 2].lower() in _SENTENCE_VERBS


def _number_like(part: str, nxt: str | None = None, *, sentence_start: bool = False) -> bool:
    """A number-like token (see _NUMBER_LIKE) or a number word. A capitalised word ("Bo", "So", _word_like)
    is not one, unless it is made only of look-alike letters and stands right before a dose or count
    unit: "Insulin Io units", "Zo mg", "So units" are 10, 20, 50 ("o" is the look-alike of 0); but not
    as the first word of a sentence (sentence_start, see _sentence_start)."""
    if _word_like(part) and not (_NUMBER_LIKE.fullmatch(part) and _before_dose_unit(nxt) and not sentence_start):
        return False
    return bool(_NUMBER_LIKE.fullmatch(part)) or part.lower() in _NUMBER_WORDS


def _number_like_at(parts: list[str], i: int) -> bool:
    return _number_like(parts[i], parts[i + 1] if i + 1 < len(parts) else None,
                        sentence_start=_sentence_start(parts, i))


def has_number_or_unit(text: str) -> bool:
    """True when the text holds a digit, a percent sign or a dose / measurement unit as a word of its own.

    A unit counts when it follows a number-like token or another unit that counts ("2.5 mg", "10 units",
    "1 tab od", "InSulin O Units", "S ML") or when it is spelt in its usual case ("Omeprazole mg",
    "take two tabs nocte") or as a contextual uppercase dose unit ("Heparin IU", "METFORMIN MG").
    Unit-like words on their own do not count: "Dr L Example", "Mehta OD Clinic",
    "Test Result Units Reference range"."""
    text = text or ""
    if any(c.isdigit() for c in text) or "%" in text:
        return True
    prev_counts = False  # the previous token is number-like or a unit that counted
    parts = _parts(text)
    for i, part in enumerate(parts):
        is_unit = part.isalpha() and part.lower() in _UNIT_WORDS
        if is_unit and (part in _USUAL_SPELLING or prev_counts or _contextual_upper_unit(parts, i)):
            return True
        prev_counts = _number_like_at(parts, i)
    return False


# Frequency words carry no amount, so they need no quantity of their own ("Paracetamol 500 mg as needed prn").
_FREQUENCY_WORDS = frozenset(("od", "bd", "tds", "qds", "prn", "nocte", "mane"))
# A quantity: a number ("20", "2.5", "0,5"; ".5" once _parts strips the leading dot) or a range ("1-2",
# "2.5–5"). It must hold at least one real digit (see _is_quantity): look-alike letters mixed with digits
# ("5OO", which has_misread_number flags) count, as they did under the old whole-line rule, but a token of
# look-alike letters or a number word alone ("O", "SOO", "two") is not a quantity ("InSulin O Units").
_NUM = r"[0-9OoSZIlB|]+(?:[.,][0-9OoSZIlB|]+)*"
_QUANTITY = re.compile(rf"{_NUM}(?:[-–\u2212\u2014]{_NUM})?")
_QUANTITY_UNIT = re.compile(rf"({_NUM}(?:[-–\u2212\u2014]{_NUM})?)([^\W\d_]+)")  # "20mg", "2.5mL", "1-2tabs"
_LIST_INDEX = re.compile(r"\(?\d{1,3}[.):]\)?")  # "1.", "2)", "(3)", "4:" at the start of a line


def _is_quantity(part: str) -> bool:
    norm = (part or "").translate(_NORM_TRANS)
    return bool(_QUANTITY.fullmatch(norm)) and any(c.isdigit() for c in norm)


# Count units (how many tablets, capsules, drops, puffs). A number word ("one tablet", "two tabs", "half a
# tab") or "a" / "an" is their quantity too; a dose or measurement unit (mg, mL, units, ...) needs digits.
_COUNT_UNITS = frozenset(("tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules",
                          "puff", "puffs", "drop", "drops"))
# The plural of a count unit with no number is the name of the form ("Paracetamol tablets as needed",
# "Eye drops nocte"), not a count whose number was lost.
_COUNT_PLURALS = frozenset(("tabs", "tablets", "caps", "capsules", "puffs", "drops"))
# ... unless the plural stands between a capitalised medicine and a frequency word: "Salbutamol puffs prn"
# lost its count ("2 puffs"). Words that name the form with the plural are not medicines ("Eye drops nocte").
_FORM_NAMES = frozenset(("eye", "ear", "nasal", "nose", "mouth", "throat", "skin"))
# Header words of a lab table: a line of them and a unit is a column header, not a value that went missing
# ("Analyte (mmol/L)", "Test Units"); a test name with a unit and no value is ("Glucose (mmol/L)").
_HEADER_WORDS = frozenset(("analyte", "test", "tests", "parameter", "parameters", "investigation",
                           "investigations", "result", "results", "value", "values", "unit", "units",
                           "reference", "range", "interval", "flag", "name", "method", "specimen"))
_COLUMN_NAMES = frozenset(("analyte", "test", "tests", "parameter", "parameters", "investigation", "investigations",
                           "name", "method", "specimen"))
_COUNT_WORDS = _NUMBER_WORDS | {"a", "an"}
# Unit words that count only next to a number in has_number_or_unit (they collide with initials and words:
# "G Sample", "Department of Mol Biology"). Right before a unit or frequency word that counts they are
# units too ("Paracetamol g prn", "Insulin units bd").
_AMBIGUOUS_UNITS = frozenset(("g", "l", "mol", "iu", "unit", "units"))
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*(?:[-\u2013\u2212\u2014]\d+(?:[.,]\d+)*)?")  # a value written in digits only
# Words that take the number before them, so that number is not the value of a unit written before it
# ("Omeprazole mg 7 days", "Omeprazole mg x 2 weeks").
_TAKES_NUMBER = frozenset(("day", "days", "week", "weeks", "wk", "wks", "month", "months", "year", "years",
                           "hour", "hours", "hr", "hrs", "h", "min", "mins", "minute", "minutes", "times",
                           "x", "doses", "dose")) | _UNIT_WORDS


def units_without_quantity(text: str) -> list[str]:
    """The units of the text that count (as in has_number_or_unit) but have no quantity of their own.

    A unit's quantity is the token right before it: a number with a real digit ("20 mg", "2.5 mg",
    ".5 mg", "1-2 tabs"), or a unit that has its quantity ("5 mmol/L", "1 tab od"); or the number is
    written together with the unit ("20mg"). Nothing else stands in for it: not a list number at the
    start of the line ("1. Omeprazole mg"), a duration ("Omeprazole mg for 7 days"), another medicine's
    dose ("Amlodipine 5 mg and Omeprazole mg") or any other digit on the line. Besides:
      - frequency words (od, bd, tds, qds, prn, nocte, mane) need no quantity ("Apply the cream bd");
      - a count unit (tab, cap, drop, puff, ...) also takes a number word or "a" ("Take one tablet at
        night"); its plural without a number names the form ("Paracetamol tablets as needed"); and a
        singular one that starts the line before a word is the form of the medicine ("tab Metformin 500 mg");
      - a dose or measurement unit written before its value, as in lab tables ("Glucose (mmol/L) 5.4"),
        takes the number right after it (after any units of its own), written in digits only, unless that
        number belongs to the word after it ("Omeprazole mg 7 days", "Omeprazole mg 1 tab od");
      - but a frequency word right after a capitalised name, with no dose before it, marks a lost dose
        ("Amitriptyline nocte", "Bisoprolol od"), while one after a form or a word does not ("Apply the
        cream bd", "Salbutamol inhaler prn"); and g, l, mol, iu, unit(s) count as units right before a
        unit or frequency word that counts ("Paracetamol g prn")."""
    chunks = (text or "").split()
    if chunks and _LIST_INDEX.fullmatch(chunks[0]):
        chunks = chunks[1:]
    parts = _parts(" ".join(chunks))
    counted = [False] * len(parts)
    prev_counts = False  # the previous token is number-like, so a unit after it counts
    for i, part in enumerate(parts):
        counted[i] = (part.isalpha() and part.lower() in _UNIT_WORDS
                      and (part in _USUAL_SPELLING or prev_counts or _contextual_upper_unit(parts, i)))
        prev_counts = _number_like_at(parts, i) or _is_quantity(part)
    for i in range(len(parts) - 2, -1, -1):
        if not counted[i] and counted[i + 1] and parts[i].lower() in _AMBIGUOUS_UNITS and not _word_like(parts[i]):
            counted[i] = True

    def value_after(i: int) -> bool:
        j = i + 1
        while j < len(parts) and parts[j].isalpha() and parts[j].lower() in _UNIT_WORDS:
            j += 1  # its own compound units: "mmol/L 5.4", "mg/dL 98"
        if j >= len(parts) or not _DIGITS.fullmatch(parts[j]):
            return False
        return j + 1 >= len(parts) or parts[j + 1].lower() not in _TAKES_NUMBER

    words = [p.lower() for p in parts if p.lower() not in _UNIT_WORDS]
    units_at = [i for i, p in enumerate(parts) if p.lower() in _UNIT_WORDS]
    header_after_unit = bool(units_at) and any(p.lower() in _HEADER_WORDS for p in parts[units_at[0] + 1:])
    # A column header: only header words, and either a word that names the first column ("Analyte
    # (mmol/L)", "Test Result Units") or header words on both sides of the unit ("Result (mmol/L)
    # Reference range"). "Result mmol/L", "Value (mg)", "Reference range mmol/L" may be a row whose value
    # went missing, so they are not headers.
    header_line = (bool(words) and all(w in _HEADER_WORDS for w in words)
                   and (any(w in _COLUMN_NAMES for w in words) or header_after_unit))
    out = []
    prev_ok = False  # the previous token is a quantity, or a unit that has its quantity
    for i, part in enumerate(parts):
        if counted[i]:
            low = part.lower()
            if low in _FREQUENCY_WORDS:
                if not prev_ok and i and _word_like(parts[i - 1]) and not counted[i - 1]:
                    out.append(part)  # "Amitriptyline nocte": the dose between name and frequency is gone
                continue  # prev_ok carries over: "1 tab od"
            ok = prev_ok
            if not ok and low in _COUNT_UNITS:
                before = parts[i - 1].lower() if i else ""
                lost_count = (low in _COUNT_PLURALS and 0 < i < len(parts) - 1 and _word_like(parts[i - 1])
                              and before not in _FORM_NAMES and parts[i + 1].lower() in _FREQUENCY_WORDS
                              and counted[i + 1])  # "Salbutamol puffs prn"
                ok = (before in _COUNT_WORDS or (low in _COUNT_PLURALS and not lost_count)
                      or (i == 0 and i + 1 < len(parts) and parts[i + 1].isalpha() and not counted[i + 1]))
            if not ok and low not in _COUNT_UNITS:
                ok = value_after(i) or header_line
            if not ok:
                out.append(part)
            prev_ok = ok
            continue
        m = _QUANTITY_UNIT.fullmatch(part)
        attached = bool(m) and any(c.isdigit() for c in m.group(1)) and m.group(2).lower() in _UNIT_WORDS
        prev_ok = attached or _is_quantity(part)
    return out


def number_lost(text: str) -> bool:
    """True when a unit counts (see has_number_or_unit) but has no quantity of its own (units_without_quantity:
    "Omeprazole mg", "Insulin glargine IZ Units", "1. Omeprazole mg", "Omeprazole mg for 7 days",
    "Amlodipine 5 mg and Omeprazole mg"). The number that went with it was probably lost or misread; a
    digit elsewhere on the line does not stand in for it. Frequency words, count units with a number word
    and forms ("Take one tablet at night", "Eye drops nocte", "tab Metformin 500 mg") are not lost numbers."""
    return has_number_or_unit(text) and bool(units_without_quantity(text))


# Misread units that a printed reader makes of mg, mL and mcg ("Metformin SOO my").
_MISREAD_UNITS = frozenset(("my", "rng", "mq", "mI", "rnl", "rnL", "rncg", "mcq", "rnmol"))
_NOT_A_NUMBER = frozenset(("so", "is", "os", "sos", "oz"))  # words made of look-alike letters, in any case
# Dose units: a look-alike word in capitals right before one of these is a misread number after all
# ("Levothyroxine SO mcq": 50 mcg), while before a form or count it is the word ("Timolol OS drops": left eye).
_DOSE_UNITS = frozenset(("mcg", "µg", "ug", "mg", "g", "kg", "ml", "l", "dl", "mmol", "mol", "miu", "iu"))


# Split only whole dose tokens. A unit suffix inside an identifier is not a separate unit.
_JOINED_DOSE = re.compile(rf"({_NUM})((?i:{'|'.join(sorted(_UNIT_WORDS, key=len, reverse=True))}))")
_BAD_UNITS_PAT = "|".join(re.escape(u) for u in sorted(_MISREAD_UNITS, key=len, reverse=True))
_JOINED_BAD = re.compile(rf"({_NUM})({_BAD_UNITS_PAT}|q)")


def _letter_quantity_ok(quantity: str, *, allow_so_dose: bool) -> bool:
    """Positive OCR evidence for a letter-only quantity attached to a unit ("SOOmy", "Z.Smy", "SOmcq",
    "ZOrng", "lOmI"), rejecting word-shaped prefixes ("Somy", "Bomy", "Sosmy") and single letters ("Blog")."""
    if _word_like(quantity):
        return False
    if quantity.lower() in _NOT_A_NUMBER and not (allow_so_dose and quantity == "SO"):
        return False
    return len(quantity) >= 2 and (any(c in ".," for c in quantity) or any(c.isupper() for c in quantity) or "|" in quantity)


def _misread_parts(text: str) -> list[str]:
    raw = _parts(text)
    parts = []
    for idx, token in enumerate(raw):
        bad = _JOINED_BAD.fullmatch(token)
        if bad:
            quantity, unit = bad.groups()
            if unit == "q":
                if any(c.isdigit() for c in quantity) and idx + 1 < len(raw) and raw[idx + 1].lower() in ("dl", "l"):
                    parts.extend((quantity, unit))
                    continue
            elif any(c.isdigit() for c in quantity) or _letter_quantity_ok(quantity, allow_so_dose=True):
                parts.extend((quantity, unit))
                continue
        match = _JOINED_DOSE.fullmatch(token)
        if match:
            quantity, unit = match.groups()
            # All-letter words can end in a short unit ("Blog"). Require stronger evidence
            # than a single letter unless the amount has a digit or decimal separator.
            if (any(c.isdigit() or c in ".," for c in quantity)
                    or (len(unit) > 1
                        and (unit.islower() or unit in _USUAL_SPELLING or unit in _UPPER_DOSE_UNITS)
                        and _letter_quantity_ok(quantity, allow_so_dose=(unit.lower() in _DOSE_UNITS)))):
                parts.extend((quantity, unit))
                continue
        parts.append(token)
    return parts


def has_misread_number(text: str) -> bool:
    """True when a token of look-alike letters, with no real digit or with digits mixed with look-alike
    letters, stands right before a unit or a misread unit ("Metformin SOO my", "Atorvastatin ZO mg").
    Used when the misread-digit check is on (FLAG_MISREAD_DIGITS, on by default in Scanner and /api/ocr)."""
    parts = _misread_parts(text)
    for i, (a, b) in enumerate(zip(parts, parts[1:])):
        # "Insulin So units": 50; not "So units were checked twice"
        before_unit = not a.isupper() and _before_dose_unit(b) and not _sentence_start(parts, i)
        word = a.lower() in _NOT_A_NUMBER and not (a.isupper() and (b in _MISREAD_UNITS or b.lower() in _DOSE_UNITS))
        if (not _NUMBER_LIKE.fullmatch(a) or not any(c.isalpha() for c in a)
                or (word and not (before_unit and b.lower() not in _COUNT_UNITS))  # "So tablets were stopped"
                or (_word_like(a) and not before_unit)):
            continue
        if b in _MISREAD_UNITS or (b.isalpha() and b.lower() in _UNIT_WORDS):
            return True
    return False


def has_misread_unit(text: str) -> bool:
    """True when a number with real digits stands right before a misread unit: "Levothyroxine 50 mcq OD",
    "Lactulose 10 mI bd", "Haemoglobin 11.8 q/dL" (q for g before /dL or /L). Used with the misread-digit
    check (FLAG_MISREAD_DIGITS), like has_misread_number."""
    parts = _misread_parts(text)
    for i in range(len(parts) - 1):
        a, b = parts[i], parts[i + 1]
        if not _is_quantity(a) or (b == "my" and re.fullmatch(r"(?:19|20)\d\d", a)):
            continue  # "Since 2019 my blood pressure": a year, then the word "my"
        if b in _MISREAD_UNITS:
            return True
        if b == "q" and i + 2 < len(parts) and parts[i + 2].lower() in ("dl", "l"):
            return True
    return False


_NUM_TOKEN_STRIP = "()[]{}:;,\"'"
_ATTACHED_UNIT_SPLIT = re.compile(rf"^([+-]?\d+(?:[.,:/\u2013-]\d+)*)(?:[a-zA-Z\u00b5%]+)$")


def numeric_tokens(text: str) -> list[str]:
    """Digit-bearing value tokens with decimal, sign and range punctuation preserved ('2.5' != '25')."""
    out: list[str] = []
    for raw in (text or "").translate(_NORM_TRANS).split():
        tok = raw.strip(_NUM_TOKEN_STRIP)
        if tok.endswith(".") and not tok[:-1].endswith("."):
            tok = tok[:-1]
        if not any(ch.isdigit() for ch in tok):
            continue
        m = _ATTACHED_UNIT_SPLIT.fullmatch(tok)
        out.append(m.group(1) if m else tok)
    return out


def numbers_disagree(first_text: str, second_text: str) -> bool:
    """True when two competing readings contain different digit-bearing value sequences."""
    a, b = numeric_tokens(first_text), numeric_tokens(second_text)
    return (bool(a) or bool(b)) and a != b


# Calibrated per-word printed digit threshold (E-03): flags printed lines where a digit-bearing CRNN word
# falls below 0.60 even when surrounding confident words pull line_confidence above LOW_CONFIDENCE (e.g.
# "Net Arnt & GET6% : 1910" with "1910" at 0.43 and line mean 0.586), while keeping clean decimal prices
# such as bundled printed_receipt.png ("12.50" at 0.6637) quiet.
MIN_NUMBER_CONFIDENCE = 0.60


def printed_min_number_confidence(ln: dict, words: list[dict] | None = None) -> float | None:
    """Minimum word confidence among digit-bearing words produced by the printed reader, or None.

    Never associates printed word confidences with a chosen handwriting reading (script == "handwritten")."""
    if ln.get("script") == "handwritten":
        return None
    if "min_number_confidence" in ln:
        val = ln.get("min_number_confidence")
        return float(val) if val is not None else None
    ln_words = ln.get("words")
    if not ln_words:
        return None
    confs: list[float] = []
    for item in ln_words:
        if isinstance(item, dict):
            w = item
        elif words is not None and isinstance(item, (int, range)) and 0 <= int(item) < len(words):
            w = words[int(item)]
        else:
            continue
        if any(ch.isdigit() for ch in (w.get("text") or "")):
            if "confidence" in w and w["confidence"] is not None:
                confs.append(float(w["confidence"]))
    return min(confs) if confs else None


READINGS = ("text", "handwriting_text", "printed_text")  # the shown reading first, then the other ones

# The one switch for the misread-digit check in what ships: ocr_scanner.scanner.Scanner (v2) and the v1 lines of
# /api/ocr use it when they are not told otherwise. On: a line such as "Metformin SOO my" holds no digit,
# so without the check it gets no flag at all. Set it to False (or pass Scanner(flag_misread_digits=False))
# to turn the check off. line_confirm_numbers / ocr_scanner.scanner.confirm_numbers take the setting as an explicit
# keyword (default False there, so a caller always says which one it means).
FLAG_MISREAD_DIGITS = True


def line_confirm_reasons(ln: dict, *, words: list[dict] | None = None, script_known: bool | None = None,
                         flag_misread_digits: bool = False,
                         min_number_confidence_threshold: float | None = MIN_NUMBER_CONFIDENCE) -> list[str]:
    """Structured review reasons explaining why a line's numbers require human confirmation."""
    readings = [ln.get(k) or "" for k in READINGS]
    if script_known is None:
        script_known = "script" in ln
    routed = "handwriting_text" in ln or ln.get("script") == "handwritten"
    reasons: list[str] = []
    if not script_known and any(has_number_or_unit(t) for t in readings):
        reasons.append("script_unknown")
    elif routed and any(has_number_or_unit(t) for t in readings):
        if has_number_or_unit(readings[0]) or has_number_or_unit(readings[1]):
            reasons.append("routed_handwriting")
        else:
            reasons.append("discarded_printed_only")
    if "handwriting_text" in ln:
        p_txt = ln.get("printed_text") if ln.get("script") == "handwritten" else ln.get("text")
        if numbers_disagree(p_txt or "", ln.get("handwriting_text") or ""):
            reasons.append("numbers_disagree")
    if number_lost(readings[0]):
        reasons.append("number_lost")
    if script_known and not routed and ln.get("script", "printed") == "printed":
        min_nc = printed_min_number_confidence(ln, words=words)
        if (min_nc is not None and min_number_confidence_threshold is not None
                and min_nc < min_number_confidence_threshold):
            reasons.append("low_number_confidence")
    if flag_misread_digits:
        if any(has_misread_number(t) for t in readings):
            reasons.append("misread_number")
        if any(has_misread_unit(t) for t in readings):
            reasons.append("misread_unit")
    return reasons


def line_confirm_numbers(ln: dict, *, script_known: bool | None = None, flag_misread_digits: bool = False,
                         words: list[dict] | None = None,
                         min_number_confidence_threshold: float | None = MIN_NUMBER_CONFIDENCE) -> bool:
    """Must a person check this line's numbers against the page, whatever its confidence? (the
    confirm_numbers flag of one line; ocr_scanner.scanner.confirm_numbers is this function, torch-free here)

    ln holds the shown "text" and, when the line went to the handwriting reader, "handwriting_text" and
    (when the handwriting reading was chosen) "printed_text". Yes when:
      - the line went to the handwriting reader (or is handwritten) and any reading holds a number or unit:
        handwritten doses are misread with high confidence (2.5 mg read as 25 mg), and either reader can
        be the one that kept the digits;
      - the script is unknown (no printed / handwritten routing ran: script_known False; None means known
        when the line has a "script") and the text holds a number or unit, since it may be handwriting;
      - the shown text has a unit without its own number (number_lost: "Omeprazole mg", "1. Omeprazole mg",
        "Amlodipine 5 mg and Omeprazole mg");
      - a confirmed printed line has a digit-bearing word whose printed word confidence falls below
        min_number_confidence_threshold (MIN_NUMBER_CONFIDENCE);
      - flag_misread_digits is on and any reading has letters that look like misread digits before a unit
        ("Metformin SOO my", has_misread_number) or digits before a misread unit ("50 mcq",
        has_misread_unit). The keyword defaults to False here; the shipped pipelines pass
        FLAG_MISREAD_DIGITS (on).
    A confident printed line with its numbers in place ("1. Omeprazole 20 mg") is not flagged here; it gets
    the quieter has_numbers flag."""
    return bool(line_confirm_reasons(
        ln,
        words=words,
        script_known=script_known,
        flag_misread_digits=flag_misread_digits,
        min_number_confidence_threshold=min_number_confidence_threshold,
    ))
