"""The full scanner: orientation -> (optional deskew, off by default) -> page scanner -> detection -> routing -> recognition.

    from ocr_scanner.scanner import scan
    text, confidences = scan("photo.jpg")

`scan` returns the page text and one confidence (0 to 1) per text line. `Scanner.run` returns the
full result: every line with its box, script (printed or handwritten), confidence, a
low-confidence flag, a confirm-numbers flag (a number or unit in a line that went to the
handwriting reader, or a unit without a number of its own: always to be checked by a person), a
has-numbers flag (the shown text holds a number or unit; quieter, for printed lines), plus what the
orientation and deskew steps did.

Printed lines are read word by word by the frozen printed recogniser (ocr_scanner.pipeline, unchanged).
Lines whose words look handwritten are cut out as straightened rectangles and read by the
handwriting recogniser (ocr_scanner.handwriting) too; its reading replaces the printed one only when its
confidence is higher. On validation this keeps printed pages at least as good as printed-only
reading, while still reading most handwriting with the handwriting model.
"""
from __future__ import annotations

import re
import threading
import time

import numpy as np
from PIL import Image, ImageOps

from ocr_scanner import orientation as O
from ocr_scanner import scriptclf
from ocr_scanner import common
from ocr_scanner.common import drop_empty_lines, has_misread_number, has_number_or_unit, line_confirm_numbers, number_lost  # noqa: F401
from ocr_scanner.handwriting import HandwritingReader
from ocr_scanner.crop import rect_crop
from ocr_scanner.pipeline import OcrPipeline, apply_input_transform, line_confidence, to_rgb  # noqa: F401 (line_confidence: benchmarks)

LOW_CONFIDENCE = 0.5  # lines below this are flagged
ORIENT_MIN_CONF = 0.6  # a turn is applied only when the classifier is at least this sure
HW_LINE_SHARE = 0.5  # a line is handwritten when its words' mean P(handwritten) reaches this
NUMERIC_DISAGREE_MARGIN = 0.12  # extra handwriting confidence required to override differing printed digits
PHANTOM_SHORT_CONF = 0.46  # low-confidence 1-2 char TrOCR hallucination threshold on inkless/speck crops
_RULE_TEXT = re.compile(r"[-_=.:~\u2013\u2014\u00b7]{2,}")  # a printed reading of dashes / dots / rules only
_LETTER = re.compile(r"[^\W\d_]")
_ALNUM = re.compile(r"[^\W_]")
_DEFAULT: "Scanner | None" = None
_DEFAULT_LOCK = threading.Lock()  # scan() builds _DEFAULT once, even when called from several threads at once


def _public_hw_model_id(name: str | None) -> str | None:
    """Stable public identifier for the handwriting model without leaking local absolute filesystem paths."""
    if not name:
        return None
    import os
    if os.path.isabs(name):
        base = os.path.basename(os.path.normpath(name))
        return f"local:{base}" if base else "local"
    return name


class Scanner:
    """Holds all models. Stages can be switched off for ablations."""

    def __init__(self, orientation: bool = True, deskew: bool = False, handwriting: bool = True,
                 page_scanner: bool = True, postcorrect: bool = False, weights: str = "finetuned",
                 flip_check: bool = True, mask_neighbours: bool = False, flag_misread_digits: bool | None = None,
                 hw_beams: int = 1, model_root: str | None = None):
        """model_root: a folder laid out like this repository (models/ocr/, checkpoints/; see
        ocr_scanner.common.model_files) to load every model from; default ocr_scanner.common.MODEL_ROOT (the repository,
        or the folder in the environment variable OCR_MODEL_ROOT)."""
        if postcorrect:
            # Withdrawn: on medical text it rewrites drug names and units (digoxin -> dioxin,
            # mmol -> mol), and the evaluation found no gain from it (reports/final_report.md).
            raise ValueError("Lexicon post-correction is switched off: it changes medicine names and units.")
        files = common.model_files(model_root) if model_root else None
        self.ocr = OcrPipeline.load(weights, use_scanner=page_scanner, model_root=model_root)
        self.orient = (O.load_orient(files["orientation"]) if files else O.load_orient()) if orientation else None
        self.do_deskew = deskew
        self.flip_check = flip_check
        self.clf = (scriptclf.load_clf(files["scriptclf"]) if files else scriptclf.load_clf()) if handwriting else None
        # hw_beams: beam width of the handwriting decoder (1: greedy, the default). Experiment, original
        # "Handwriting decoding (experiment)"; it changes only what the handwriting reader reads.
        hw_kw = {"model_root": model_root} if model_root else {}
        self.hw = HandwritingReader(num_beams=hw_beams, **hw_kw) if handwriting else None
        self.postcorrect = postcorrect
        # Paint out words of neighbouring lines inside a handwriting line's crop (ocr_scanner.crop.rect_crop).
        # Off by default: its effect on real handwriting (GNHK) has not been measured yet.
        self.mask_neighbours = mask_neighbours
        # Also flag lines whose digits look misread as letters ("Metformin SOO my"), in any of their readings.
        # On by default (None: ocr_scanner.common.FLAG_MISREAD_DIGITS, the same switch as v1 in /api/ocr); measured
        # only on invented lines, not on real pages (original project README, "Measured on synthetic data only").
        self.flag_misread_digits = common.FLAG_MISREAD_DIGITS if flag_misread_digits is None else bool(flag_misread_digits)

    def _run_printed(self, pil_img: Image.Image) -> dict:
        try:
            return self.ocr.run(pil_img, keep_page=True, retain_empty_lines=True)
        except TypeError:
            return self.ocr.run(pil_img, keep_page=True)

    def run(self, image: Image.Image) -> dict:
        t0 = time.perf_counter()
        w0, h0 = image.size
        if w0 <= 0 or h0 <= 0:
            raise ValueError("image width and height must be positive")
        img = np.asarray(to_rgb(image))
        in_h, in_w = img.shape[:2]
        transform_steps: list[dict] = []
        pre = {"quarter_turns": 0, "orientation_confidence": None, "deskew_degrees": 0.0, "flip_check": None}
        if self.orient is not None:
            k, conf = O.predict_k(self.orient, img)
            pre["orientation_confidence"] = round(conf, 4)
            if k and conf >= ORIENT_MIN_CONF:
                h_in, w_in = img.shape[:2]
                aspect = max(h_in, w_in) / max(1, min(h_in, w_in))
                needs_verify = (aspect >= 2.5 or min(h_in, w_in) < 300 or conf < 0.96)
                accept = True
                if needs_verify and hasattr(self.ocr, "detect") and hasattr(self.ocr, "recognise"):
                    accept, details = O.verify_turn(self.ocr, img, k)
                    pre["turn_check"] = details
                    if accept and details.get("chosen_k"):
                        k = int(details["chosen_k"])
                if accept:
                    transform_steps.append({"op": "upright", "k": k, "w": w_in, "h": h_in})
                    img, pre["quarter_turns"] = O.upright(img, k), k
        if self.do_deskew:
            w_pre, h_pre = img.shape[1], img.shape[0]
            img, angle = O.deskew(img)
            if angle != 0.0:
                transform_steps.append({"op": "rotate", "angle": float(angle), "w": w_pre, "h": h_pre})
            pre["deskew_degrees"] = round(angle, 2)
        base = self._run_printed(Image.fromarray(img))
        page = base.pop("page_image")
        words = base["words"]
        boxes = np.array([w["box"] for w in words], float).reshape(-1, 4)
        if self.orient is not None and self.flip_check:
            margin, n = O.flip_margin(self.ocr.rec, page, boxes)
            pre["flip_check"] = {"margin": round(margin, 4), "crops": n, "flipped": bool(margin < -O.FLIP_MARGIN)}
            if margin < -O.FLIP_MARGIN:  # still upside down: turn it and read again
                w_pre, h_pre = img.shape[1], img.shape[0]
                transform_steps.append({"op": "upright", "k": 2, "w": w_pre, "h": h_pre})
                img = O.upright(img, 2)
                pre["quarter_turns"] = (pre["quarter_turns"] + 2) % 4
                scan1 = base.get("scanner") if isinstance(base.get("scanner"), dict) else {}
                passes1 = dict(scan1.get("passes") or {})
                if isinstance(self.ocr, OcrPipeline) and scan1.get("page_found") is not None and scan1.get("corners") is not None:
                    c1 = np.asarray(scan1["corners"], float)
                    rot_corners = np.stack([w_pre - c1[:, 0], h_pre - c1[:, 1]], 1).tolist()
                    hint = {"page_found": bool(scan1["page_found"]),
                            "confidence": float(scan1["confidence"] or 0.0),
                            "corners_source": rot_corners}
                    base = self.ocr.run(Image.fromarray(img), keep_page=True, scanner_hint=hint, retain_empty_lines=True)
                else:
                    base = self._run_printed(Image.fromarray(img))
                if isinstance(base.get("scanner"), dict) and passes1:
                    p2 = dict(base["scanner"].get("passes") or {})
                    base["scanner"]["passes"] = {
                        k_p: int(passes1.get(k_p, 0)) + int(p2.get(k_p, 0)) + (2 if k_p == "recognise" and n > 0 else 0)
                        for k_p in set(passes1) | set(p2)
                    }
                page = base.pop("page_image")
                words = base["words"]
                boxes = np.array([w["box"] for w in words], float).reshape(-1, 4)
        p_hw = np.zeros(len(words))
        if self.clf is not None and len(words):
            crops = [page[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] for x0, y0, x1, y1 in boxes]
            p_hw = scriptclf.handwritten_prob(self.clf, crops)
        lines, hw_idx, hw_crops = [], [], []
        for ln in base["lines"]:
            share = route_share(p_hw[ln["words"]])
            entry = {"text": ln["text"], "box": ln["box"], "confidence": ln["confidence"], "script": "printed",
                     "handwritten_share": round(share, 3), "words": ln["words"]}
            if "source_quad" in ln:
                entry["source_quad"] = ln["source_quad"]
            if self.hw is not None and is_routed(share):
                b = boxes[ln["words"]]
                quads = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1)  # (n, 4, 2)
                hw_idx.append(len(lines))
                mask = getattr(self, "mask_neighbours", False)
                hw_crops.append(rect_crop(page, quads.reshape(-1, 2), words=list(quads) if mask else None))
            lines.append(entry)
        if hw_crops:
            for i, crop, (text, conf) in zip(hw_idx, hw_crops, self.hw.read(hw_crops)):
                p_text, p_conf = lines[i]["text"], lines[i]["confidence"]
                lines[i].update(handwriting_text=text, handwriting_confidence=round(conf, 4),
                                numbers_disagree=common.numbers_disagree(p_text, text))
                use_hw, why = choose_reading(p_text, p_conf, text, conf, crop)
                if why:
                    lines[i]["handwriting_rejected"] = why
                elif use_hw:
                    lines[i].update(printed_text=p_text, printed_confidence=p_conf,
                                    text=text, confidence=round(conf, 4), script="handwritten")
        routed = self.clf is not None and self.hw is not None  # else "printed" only means "not checked"
        misread = getattr(self, "flag_misread_digits", None)
        misread = common.FLAG_MISREAD_DIGITS if misread is None else misread
        for ln in lines:
            ln["script_known"] = bool(routed)
            ln.setdefault("numbers_disagree", False)
            min_nc = common.printed_min_number_confidence(ln, words=words)
            ln["min_number_confidence"] = round(min_nc, 4) if min_nc is not None else None
            reasons = common.line_confirm_reasons(ln, words=words, script_known=routed, flag_misread_digits=misread)
            ln["confirm_reasons"] = reasons
            ln["low_confidence"] = bool(ln["confidence"] < LOW_CONFIDENCE)
            ln["confirm_numbers"] = bool(reasons)
            ln["has_numbers"] = has_number_or_unit(ln["text"])
        lines = drop_empty_lines(lines, words)
        out = {"text": "\n".join(ln["text"] for ln in lines), "confidences": [ln["confidence"] for ln in lines],
               "lines": lines, "words": words, "preprocessing": pre, "page": base["page"], "source": base["source"],
               "scanner": base["scanner"], "models": {**(base["models"] if isinstance(base["models"], dict) else {}),
                                                      "handwriting": _public_hw_model_id(getattr(self.hw, "name", None))},
               "seconds": round(time.perf_counter() - t0, 3)}
        return apply_input_transform(out, input_width=in_w, input_height=in_h, steps=transform_steps)


def route_share(word_handwritten_probs) -> float:
    """A line's handwriting share: the mean P(handwritten) of its words (0 for a line without words).

    The mean is taken in the input's dtype (float32 from the script classifier) and only then converted
    to a Python float, as Scanner.run did before this helper: averaging in float64 instead moves some
    lines from exactly 0.5 to just below it, so they would skip the handwriting reader."""
    p = np.asarray(word_handwritten_probs)
    return float(np.mean(p)) if p.size else 0.0


def is_routed(share: float) -> bool:
    """Is the line also read by the handwriting reader?"""
    return share >= HW_LINE_SHARE


def has_handwriting_ink(crop: np.ndarray | None) -> bool:
    """True when a line crop contains enough dark stroke contrast and vertical span for real characters.

    Preserves faint genuine '1' strokes and narrow upright digits while flagging blank strips and tiny
    1-3 px dust specks on which TrOCR hallucinates '1' at ~0.33 confidence."""
    if crop is None or crop.size == 0:
        return False
    g = crop.astype(np.float32).mean(2) if crop.ndim == 3 else crop.astype(np.float32)
    paper = float(np.median(g))
    dark = float(np.percentile(g, 1))
    contrast = paper - dark
    if contrast < 16.0:
        return False
    ink = g < (paper - max(12.0, 0.35 * contrast))
    H, W = ink.shape
    ink_pixels = int(ink.sum())
    rows = np.flatnonzero(ink.any(1))
    if len(rows) == 0:
        return False
    v_span = int(rows[-1] - rows[0] + 1)
    min_span = min(5, max(2, int(round(0.20 * H))))
    return bool(ink_pixels >= 10 and v_span >= min_span)


def choose_reading(printed_text: str, printed_confidence: float, handwriting_text: str,
                   handwriting_confidence: float, crop: np.ndarray | None = None, *,
                   numeric_margin: float = NUMERIC_DISAGREE_MARGIN) -> tuple[bool, str]:
    """For a routed line: (use the handwriting reading?, why it was rejected or "").

    The handwriting reading is rejected when keep_printed says the printed reading must stay (rules and
    dashes), or when a crop lacks character ink and TrOCR returned a short low-confidence phantom token
    (such as '1' at ~0.33 on blank crops or specks). When one reading is empty and the other is valid,
    the non-empty one is kept. When both readings are non-empty and their numeric values disagree,
    handwriting must exceed printed confidence by numeric_margin to replace printed digits."""
    keep, why = keep_printed(printed_text, handwriting_text, crop)
    if keep:
        return False, why
    p_clean = (printed_text or "").strip()
    h_clean = (handwriting_text or "").strip()
    printed_empty, hw_empty = not p_clean, not h_clean
    if hw_empty:
        return False, ""
    if crop is not None and not has_handwriting_ink(crop):
        compact_hw = "".join(h_clean.split())
        if len(compact_hw) <= 2 and handwriting_confidence < PHANTOM_SHORT_CONF:
            return False, "crop lacks handwriting ink for short low-confidence reading"
    if printed_empty:
        return True, ""
    if common.numbers_disagree(p_clean, h_clean):
        return bool(handwriting_confidence >= printed_confidence + numeric_margin), ""
    return bool(handwriting_confidence > printed_confidence), ""


def confirm_numbers(ln: dict, script_known: bool | None = None, misread_digits: bool = False, *,
                    flag_misread_digits: bool | None = None, words: list[dict] | None = None) -> bool:
    """Must a person check this line's numbers against the page, whatever its confidence?

    The decision is ocr_scanner.common.line_confirm_numbers (torch-free; see there). flag_misread_digits (the
    Scanner option of the same name, on in Scanner by default) also flags letters that look like misread
    digits before a unit ("Metformin SOO my") in any of the line's readings; misread_digits is its older
    name. Here both default to False: say which setting you mean (Scanner passes its own).
    """
    flag = misread_digits if flag_misread_digits is None else flag_misread_digits
    return line_confirm_numbers(ln, script_known=script_known, flag_misread_digits=flag, words=words)


def looks_like_rule(crop: np.ndarray) -> bool:
    """True when a line crop holds a horizontal rule or a row of dashes / dots: the ink lies in a
    thin band (at most a fifth of the crop height) yet runs along at least half of its width."""
    if crop is None or crop.size == 0:
        return False
    g = crop.astype(np.float32).mean(2) if crop.ndim == 3 else crop.astype(np.float32)
    paper, dark = float(np.median(g)), float(np.percentile(g, 1))
    if paper - dark < 40:  # no clear ink
        return False
    ink = g < (paper + dark) / 2
    H, W = ink.shape
    rows = np.flatnonzero(ink.sum(1) > 0.02 * W)
    if len(rows) == 0:
        return False
    band = rows[-1] - rows[0] + 1
    cols = ink[rows[0]:rows[-1] + 1].any(0)
    span = np.flatnonzero(cols)
    return bool(band <= 0.2 * H and (span[-1] - span[0] + 1) >= 0.5 * W)


def keep_printed(printed: str, handwriting: str, crop: np.ndarray | None = None) -> tuple[bool, str]:
    """Must the printed reading stay, whatever the handwriting reader's confidence? (decision, reason)

    The handwriting reader (TrOCR) invents words for lines without letters: it read a row of dashes
    as "sentence Valuable" with confidence 0.63 (IAM test line 02658). So when the printed reader saw
    only dashes, dots or rules (2 or more of them), or saw no letters or digits on a crop whose ink
    is a thin horizontal band, an alphabetic handwriting reading does not replace it."""
    if not _LETTER.search(handwriting or ""):
        return False, ""
    compact = "".join((printed or "").split())
    if _RULE_TEXT.fullmatch(compact):
        return True, "printed reading is a rule / row of dashes"
    if not _ALNUM.search(compact) and crop is not None and looks_like_rule(crop):
        return True, "the crop holds a horizontal rule"
    return False, ""


def scan(image_path: str) -> tuple[str, list[float]]:
    """Read a photo or scan. Returns (text, confidences): the page text, one line per text line, and
    the confidence of each of those lines (0 to 1). Loads the models on first use."""
    global _DEFAULT
    if _DEFAULT is None:
        with _DEFAULT_LOCK:
            if _DEFAULT is None:
                _DEFAULT = Scanner()
    with Image.open(image_path) as f:
        image = ImageOps.exif_transpose(f)
        image.load()
    r = _DEFAULT.run(image)
    return r["text"], r["confidences"]
