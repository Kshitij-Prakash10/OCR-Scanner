"""The OCR pipeline: scanner stage -> text detection -> text recognition -> ordered text.

    from ocr_scanner.pipeline import OcrPipeline
    result = OcrPipeline.load().run(Image.open("photo.jpg"))
    result["text"]; result["words"]; result["lines"]

Stage 1 is the page scanner (ocr_scanner.page.infer.detect + ocr_scanner.page.geometry.warp).
It was trained on photos of a page lying on a surface, and its quad is not always exact, so its crop
is only used when it is safe (`scanner_decision`): the page must be found with enough confidence, and
the quad must contain the text that the detector finds on the uncropped photo. Otherwise the whole
photo goes on to OCR. This keeps scans and screenshots (no page border) from being cropped wrongly.

The page scanner's model code (ocr_scanner.page.infer, .geometry: scikit-learn, scipy) is imported only
when the stage is used (use_scanner=True).
"""
from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image

from ocr_scanner import models
from ocr_scanner.common import drop_empty_lines, group_lines, model_files, union

MAX_SIDE = 2400  # px; larger photos are reduced first (the scanner's own working size)
# scanner confidence needed to use its crop: the scanner's own threshold, ocr_scanner.page.infer.MIN_CONFIDENCE
# (written out so that importing this module does not import the scanner; tests/test_pipeline.py checks they match)
SCAN_MIN_CONF = 0.60
SCAN_MIN_TEXT_INSIDE = 0.98  # share of detected word centres that must lie inside the page quad
SCAN_MAX_AREA = 0.9  # a quad covering more of the photo than this changes nothing useful; skip the warp
SCAN_MIN_WORDS_KEPT = 0.98  # the flattened page must keep this share of the words found on the photo
SCAN_MIN_CONF_GAIN = 0.02  # ... and its mean recognition confidence must beat the photo's by this much (set on validation)
SCAN_MAX_WARP_SLOPE_DEG = 3.0  # residual row tilt beyond which a warp must not worsen horizontal lines
SCAN_MAX_SLOPE_WORSEN_DEG = 2.0  # maximum allowed tilt increase (deg) introduced by a candidate warp
MIN_BOX = 3  # px


def to_rgb(image: Image.Image) -> Image.Image:
    """8-bit RGB copy of any PIL image: ocr_scanner.page.convert.to_rgb (alpha on white, 16-bit grey scaled)."""
    from ocr_scanner.page.convert import to_rgb as convert
    return convert(image)


def word_confidence(conf: float) -> float:
    """A word's confidence as the pipeline stores it (4 decimals)."""
    return round(float(conf), 4)


def line_confidence(word_confidences) -> float:
    """A line's confidence as the pipeline reports it: the mean of its stored word confidences, rounded to
    4 decimals. ocr_scanner.scanner.choose_reading compares the handwriting confidence against this value, so the
    annotated-crop benchmark of the original project uses this function too."""
    return round(float(np.mean([word_confidence(c) for c in word_confidences])), 4)


def _mean_conf(rec: list[tuple[str, float]]) -> float:
    return float(np.mean([c for _, c in rec])) if rec else 0.0


def _inside(points: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Which points lie inside a convex quad or on its boundary. The corners may run either way round."""
    points = np.asarray(points, float).reshape(-1, 2)
    quad = np.asarray(quad, float)
    cross = np.stack([(b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (points[:, 0] - a[0])
                      for a, b in zip(quad, np.roll(quad, -1, 0))], 1)
    return (cross >= -1e-9).all(1) | (cross <= 1e-9).all(1)


def _row_slope_deg(boxes: np.ndarray) -> float:
    """Median baseline angle (degrees) across adjacent horizontally overlapping word pairs."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    n = len(boxes)
    if n < 3:
        return 0.0
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
    med_h = float(np.median(h))
    order = np.argsort(cx, kind="stable")
    angles: list[float] = []
    for pos_i in range(n):
        i = int(order[pos_i])
        best_j = -1
        best_gap = np.inf
        for pos_j in range(pos_i + 1, n):
            j = int(order[pos_j])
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
            ang = float(np.degrees(np.arctan2(cy[j] - cy[i], dx)))
            if abs(ang) > 25.0:
                continue
            if gap < best_gap:
                best_gap = gap
                best_j = j
        if best_j >= 0:
            angles.append(float(np.degrees(np.arctan2(cy[best_j] - cy[i], cx[best_j] - cx[i]))))
    return float(np.median(angles)) if len(angles) >= 2 else 0.0


def _project_boxes_homography(boxes: np.ndarray, H_mat: np.ndarray) -> np.ndarray:
    """Project axis-aligned boxes (N, 4) through 3x3 homography H_mat into axis-aligned bounds (N, 4)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros((0, 4), float)
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    corners = np.stack([
        np.stack([x0, y0], 1),
        np.stack([x1, y0], 1),
        np.stack([x1, y1], 1),
        np.stack([x0, y1], 1),
    ], 1).reshape(-1, 2)
    hc = np.hstack([corners, np.ones((len(corners), 1))]) @ H_mat.T
    proj = (hc[:, :2] / np.where(np.abs(hc[:, 2:]) > 1e-12, hc[:, 2:], 1e-12)).reshape(-1, 4, 2)
    return np.stack([proj[:, :, 0].min(1), proj[:, :, 1].min(1), proj[:, :, 0].max(1), proj[:, :, 1].max(1)], 1)


def _warp_shears_rows(orig_slope_deg: float, warp_slope_deg: float) -> bool:
    return (abs(warp_slope_deg) > SCAN_MAX_WARP_SLOPE_DEG
            and abs(warp_slope_deg) > abs(orig_slope_deg) + SCAN_MAX_SLOPE_WORSEN_DEG)


def _box_to_quad(box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def map_source_to_input(pts: np.ndarray, steps: list[dict]) -> np.ndarray:
    """Invert an ordered sequence of forward preprocessing steps (upright / rotate) back to EXIF-transposed input px."""
    out = np.asarray(pts, float).reshape(-1, 2).copy()
    if len(out) == 0 or not steps:
        return out
    for step in reversed(steps):
        op = step["op"]
        w_pre, h_pre = float(step["w"]), float(step["h"])
        if op == "upright":
            k = int(step["k"]) % 4
            x, y = out[:, 0], out[:, 1]
            if k == 1:
                out = np.stack([y, h_pre - x], 1)
            elif k == 2:
                out = np.stack([w_pre - x, h_pre - y], 1)
            elif k == 3:
                out = np.stack([w_pre - y, x], 1)
        elif op == "rotate":
            angle = float(step["angle"])
            if angle != 0.0:
                import cv2
                M = cv2.getRotationMatrix2D((w_pre / 2.0, h_pre / 2.0), angle, 1.0)
                c, s = abs(M[0, 0]), abs(M[0, 1])
                nw, nh = int(h_pre * s + w_pre * c), int(h_pre * c + w_pre * s)
                M[0, 2] += nw / 2.0 - w_pre / 2.0
                M[1, 2] += nh / 2.0 - h_pre / 2.0
                M3 = np.vstack([M, [0.0, 0.0, 1.0]])
                Minv = np.linalg.inv(M3)
                cv_pts = np.hstack([out - 0.5, np.ones((len(out), 1))]) @ Minv.T
                out = cv_pts[:, :2] + 0.5
    return out


def apply_input_transform(result: dict, *, input_width: int, input_height: int,
                          steps: list[dict] | None = None) -> dict:
    """Populate additive input-frame dimensions and quadrilaterals by inverting preprocessing steps."""
    steps = steps or []
    result["input"] = {"width": int(input_width), "height": int(input_height)}
    for w in result.get("words", []):
        sq = w.get("source_quad")
        pts = np.asarray(sq, float) if sq is not None else _box_to_quad(w["box"])
        w["input_quad"] = map_source_to_input(pts, steps).round(1).tolist()
    for ln in result.get("lines", []):
        sq = ln.get("source_quad")
        if sq is not None:
            pts = np.asarray(sq, float)
        elif ln.get("words") and result.get("words"):
            w_quads = [result["words"][idx].get("source_quad") for idx in ln["words"]
                       if 0 <= idx < len(result["words"])]
            if all(q is not None for q in w_quads) and w_quads:
                all_pts = np.asarray(w_quads, float).reshape(-1, 2)
                pts = _box_to_quad([all_pts[:, 0].min(), all_pts[:, 1].min(),
                                    all_pts[:, 0].max(), all_pts[:, 1].max()])
            else:
                pts = _box_to_quad(ln["box"])
        else:
            pts = _box_to_quad(ln["box"])
        ln["input_quad"] = map_source_to_input(pts, steps).round(1).tolist()
    sc = result.get("scanner")
    if isinstance(sc, dict):
        if sc.get("corners") is not None:
            sc["input_corners"] = map_source_to_input(np.asarray(sc["corners"], float), steps).round(1).tolist()
        else:
            sc["input_corners"] = None
    return result


def scanner_decision(page: dict, boxes: np.ndarray, W: int, H: int) -> tuple[bool, str]:
    """Use the scanner's crop? (decision, reason). page is ocr_scanner.page.infer.detect's result."""
    if not page["page_found"]:
        return False, "no page found"
    if page["confidence"] < SCAN_MIN_CONF:
        return False, f"confidence {page['confidence']:.2f} below {SCAN_MIN_CONF}"
    from ocr_scanner.page import geometry as geo
    q = np.asarray(page["corners"], float)
    if geo._area(q) / (W * H) > SCAN_MAX_AREA:
        return False, "page fills the photo"
    if len(boxes) == 0:
        return False, "no text detected to check the crop against"
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    share = float(_inside(centres, q).mean())
    if share < SCAN_MIN_TEXT_INSIDE:
        return False, f"crop would lose text ({share:.0%} of words inside)"
    return True, "page found and all text inside"


def weights_file_ok(path: str) -> bool:
    """Whether `path` is a regular weights file of at least models.MIN_WEIGHTS_BYTES."""
    return models.weights_file_ok(path)


def load_scanner_model(model_root: str | None = None):
    """The page scanner's model bundle, or None when there is none. With a model_root other than
    common.MODEL_ROOT, its models/scanner_real.joblib (else models/scanner.joblib) is used when present
    and readable; otherwise the default (ocr_scanner.page.infer.load_model(): the one under
    common.MODEL_ROOT). Note: .joblib files use pickle deserialisation, so model_root must be trusted."""
    from ocr_scanner import common
    from ocr_scanner.page import infer as scanner_infer
    root = os.path.abspath(model_root) if model_root else common.MODEL_ROOT
    if root != common.MODEL_ROOT:
        files = model_files(root)
        for key in ("scanner_real", "scanner_synthetic"):
            if os.path.isfile(files[key]):
                model = scanner_infer.load_model(files[key])
                if model is not None:
                    return model
    return scanner_infer.load_model()


def split_merged_boxes(img: np.ndarray, boxes: np.ndarray, scores: np.ndarray,
                       min_gap_ratio: float = 0.48) -> tuple[np.ndarray, np.ndarray]:
    """Opt-in helper (E-12): split wide boxes at demonstrable internal whitespace valleys without splitting
    decimals, thousands separators, dates, or normal single words."""
    out_b: list[np.ndarray] = []
    out_s: list[float] = []
    for box, sc in zip(boxes, scores):
        x0, y0, x1, y1 = [float(v) for v in box]
        w, h = x1 - x0, y1 - y0
        if w < 4.0 * max(h, 1.0) or h < 8.0:
            out_b.append(box)
            out_s.append(float(sc))
            continue
        crop = img[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
        if crop.size == 0:
            out_b.append(box)
            out_s.append(float(sc))
            continue
        g = crop.astype(np.float32).mean(2) if crop.ndim == 3 else crop.astype(np.float32)
        paper, dark = float(np.percentile(g, 90)), float(np.percentile(g, 5))
        if paper - dark < 35.0:
            out_b.append(box)
            out_s.append(float(sc))
            continue
        col_ink = (g < (paper - 0.35 * (paper - dark))).any(axis=0)
        nz = np.flatnonzero(col_ink)
        if len(nz) < 2:
            out_b.append(box)
            out_s.append(float(sc))
            continue
        inner = ~col_ink[nz[0]:nz[-1] + 1]
        min_gap = max(3, int(round(min_gap_ratio * h)))
        cuts: list[int] = []
        run_start = -1
        for idx, is_empty in enumerate(inner):
            if is_empty and run_start < 0:
                run_start = idx
            elif not is_empty and run_start >= 0:
                run_len = idx - run_start
                if run_len >= min_gap:
                    cuts.append(int(nz[0] + run_start + run_len // 2))
                run_start = -1
        if not cuts:
            out_b.append(box)
            out_s.append(float(sc))
            continue
        edges = [0] + cuts + [crop.shape[1]]
        parts = []
        for a, b in zip(edges, edges[1:]):
            seg = np.flatnonzero(col_ink[a:b])
            if len(seg) >= max(3, int(round(0.35 * h))):
                parts.append(np.array([x0 + a + seg[0], y0, x0 + a + seg[-1] + 1, y1], float))
        if len(parts) >= 2:
            for p in parts:
                out_b.append(p)
                out_s.append(float(sc))
        else:
            out_b.append(box)
            out_s.append(float(sc))
    return (np.asarray(out_b, float).reshape(-1, 4), np.asarray(out_s, float)) if out_b else (boxes, scores)


class OcrPipeline:
    """Holds the three models. `run` is safe to call repeatedly."""

    def __init__(self, det_model, rec_model, use_scanner: bool = True, name: dict | str = "custom",
                 model_root: str | None = None):
        """model_root: look for the page scanner's model there first (common.model_files), else use the
        default one (load_scanner_model)."""
        self.det = models.det_predictor(det_model)
        self.rec = models.rec_predictor(rec_model)
        self.use_scanner = use_scanner
        self.scanner_model = load_scanner_model(model_root) if use_scanner else None
        self.name = name

    @classmethod
    def load(cls, weights: str = "finetuned", use_scanner: bool = True,
             model_root: str | None = None) -> "OcrPipeline":
        """weights: "finetuned" (models/ocr/*.pt where present) or "pretrained" (docTR weights only).

        model_root: a folder laid out like the bundled weights/ to take every model file from (the page
        scanner's model too, if it holds one); default common.MODEL_ROOT (weights/, or $OCR_MODEL_ROOT)."""
        if weights not in ("finetuned", "pretrained"):
            raise ValueError("weights must be 'finetuned' or 'pretrained'")
        ft = weights == "finetuned"
        if model_root:
            files = model_files(model_root)
            det_path, rec_path = files["detector"], files["recogniser"]
            det_pre, rec_pre = files["detector_pretrained"], files["recogniser_pretrained"]
        else:
            det_path, rec_path = models.DET_CKPT, models.REC_CKPT  # looked up here so tests can replace them
            det_pre = rec_pre = None  # common.DET_PRETRAINED / REC_PRETRAINED
        # a stage with no valid fine-tuned checkpoint in models/ocr keeps its pretrained weights
        det = det_path if ft and weights_file_ok(det_path) else None
        rec = rec_path if ft and weights_file_ok(rec_path) else None
        if ft and rec is None and det is None:
            raise FileNotFoundError(f"no fine-tuned checkpoint in {os.path.dirname(rec_path)}; "
                                    "use weights='pretrained'")
        name = {"detector": "finetuned" if det else "pretrained", "recogniser": "finetuned" if rec else "pretrained"}
        return cls(models.load_det(ckpt=det, pretrained=det_pre), models.load_rec(ckpt=rec, pretrained=rec_pre),
                   use_scanner, name, model_root=model_root)

    def detect(self, img: np.ndarray, *, pad_small: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Word boxes (N, 4) in pixels of img and their detection scores.

        For tightly cropped small inputs (long side < 640 px), pads detection-only onto a 1024 px
        border-median canvas so docTR's detector does not upscale large glyphs and split them into
        characters; predicted boxes are mapped back and clipped to the original image bounds."""
        H, W = img.shape[:2]
        if pad_small and max(H, W) < 640:
            ring = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]], axis=0)
            bg = np.median(ring, axis=0).astype(np.uint8)
            cw, ch = max(W, 1024), max(H, 1024)
            ox, oy = (cw - W) // 2, (ch - H) // 2
            canvas = np.empty((ch, cw, 3), np.uint8)
            canvas[:] = bg
            canvas[oy:oy + H, ox:ox + W] = img
            out = self.det([canvas])[0]["words"]
            boxes = out[:, :4] * np.array([cw, ch, cw, ch]) - np.array([ox, oy, ox, oy])
            boxes = np.clip(boxes, 0, [W, H, W, H])
        else:
            out = self.det([img])[0]["words"]
            boxes = np.clip(out[:, :4] * np.array([W, H, W, H]), 0, [W, H, W, H])
        keep = (boxes[:, 2] - boxes[:, 0] >= MIN_BOX) & (boxes[:, 3] - boxes[:, 1] >= MIN_BOX)
        boxes, scores = boxes[keep], out[keep, 4]
        if getattr(self, "split_merged", False) and len(boxes):
            boxes, scores = split_merged_boxes(img, boxes, scores)
        return boxes, scores

    def recognise(self, img: np.ndarray, boxes: np.ndarray, *,
                  read_vertical: bool = True) -> list[tuple[str, float]]:
        crops = [img[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] for x0, y0, x1, y1 in boxes]
        if not crops:
            return []
        recs = [(t, float(c)) for t, c in self.rec(crops)]
        if read_vertical:
            tall_idx = [
                i for i, (crop, (txt, conf)) in enumerate(zip(crops, recs))
                if crop.shape[0] >= 40 and crop.shape[0] >= 2.2 * max(1, crop.shape[1])
                and (not txt.strip() or conf < 0.60)
            ]
            if tall_idx:
                rot_crops = []
                for i in tall_idx:
                    rot_crops.append(np.ascontiguousarray(np.rot90(crops[i], -1)))
                    rot_crops.append(np.ascontiguousarray(np.rot90(crops[i], 1)))
                rot_recs = [(t, float(c)) for t, c in self.rec(rot_crops)]
                for pos, i in enumerate(tall_idx):
                    cand_a, cand_b = rot_recs[2 * pos], rot_recs[2 * pos + 1]
                    best_t, best_c = cand_a if cand_a[1] >= cand_b[1] else cand_b
                    if len(best_t.strip()) >= 2 and best_c >= recs[i][1] + 0.12:
                        recs[i] = (best_t, best_c)
        return recs

    def run(self, image: Image.Image, keep_first_pass: bool = False, keep_page: bool = False, *,
            scanner_hint: dict | None = None, retain_empty_lines: bool = False) -> dict:
        """Full pipeline on one photo or scan. Returns the result dict described in README.md.

        Coordinate frames:
          - "page": final working image read by OCR (<= 2400 px long side, or warped page up to 2000 px);
            words[].box and lines[].box live in this frame.
          - "source": image entering OcrPipeline.run before working downscale (after any v2 upright/deskew);
            words[].source_quad and scanner.corners live in this frame.
          - "input": EXIF-transposed upload entering the pipeline (identical to source in v1; inverted across
            deskew and quarter-turns in v2); words[].input_quad, lines[].input_quad and scanner.input_corners
            live in this frame.
        retain_empty_lines keeps empty printed line candidates for internal callers (such as Scanner.run)
        so handwriting routing can recover text from crops where printed OCR returned empty."""
        t0 = time.perf_counter()
        w0, h0 = image.size
        if w0 <= 0 or h0 <= 0:
            raise ValueError("image width and height must be positive")
        img = to_rgb(image)
        W0, H0 = img.size
        s = min(1.0, MAX_SIDE / max(W0, H0))
        if s < 1:
            img = img.resize((max(1, round(W0 * s)), max(1, round(H0 * s))), Image.BOX, reducing_gap=3.0)
        W, H = img.size
        sx, sy = W / W0, H / H0
        scale_xy = np.array([sx, sy], float)
        scale_box = np.array([sx, sy, sx, sy], float)
        arr = np.asarray(img)
        det_calls, rec_calls, page_det_calls = 0, 0, 0
        boxes, scores = self.detect(arr)
        det_calls += 1
        rec = self.recognise(arr, boxes)
        rec_calls += 1
        first_pass = (boxes / scale_box).round(1).tolist()
        first_text = "\n".join(
            t for t in (" ".join(tok for tok in (rec[w][0].strip() for w in ln) if tok) for ln in group_lines(boxes))
            if t
        )
        scan = {"used": False, "reason": "scanner stage disabled", "page_found": None, "confidence": None,
                "corners": None, "input_corners": None}
        to_source = None  # maps page pixels back to the pixels of the working photo
        if self.use_scanner and (self.scanner_model is not None or scanner_hint is not None):
            from ocr_scanner.page import geometry as geo
            from ocr_scanner.page import infer as scanner_infer
            if scanner_hint is not None:
                hint_src = np.asarray(scanner_hint["corners_source"], float)
                hint_work = geo.order_corners(hint_src * scale_xy) if bool(scanner_hint["page_found"]) else hint_src * scale_xy
                page = {"page_found": bool(scanner_hint["page_found"]),
                        "confidence": float(scanner_hint["confidence"]),
                        "corners": hint_work}
            else:
                page = scanner_infer.detect(img, self.scanner_model)
                page_det_calls += 1
            used, reason = scanner_decision(page, boxes, W, H)
            corners_src = (np.asarray(page["corners"], float) / scale_xy).round(1).tolist()
            scan = {"used": used, "reason": reason, "page_found": bool(page["page_found"]),
                    "confidence": round(float(page["confidence"]), 3),
                    "corners": corners_src, "input_corners": corners_src}
            if used:
                q = np.asarray(page["corners"], float)
                pw, ph = geo.output_size(q)
                dst = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float)
                to_flat = geo.homography(q, dst)
                sl1 = _row_slope_deg(boxes)
                sl_proj = _row_slope_deg(_project_boxes_homography(boxes, to_flat))
                if _warp_shears_rows(sl1, sl_proj):
                    scan["used"] = False
                    scan["reason"] = f"crop shears text rows ({sl_proj:+.1f} deg vs {sl1:+.1f} deg)"
                else:
                    flat = geo.warp(img, q)
                    pw, ph = flat.size
                    dst = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float)
                    arr2 = np.asarray(flat)
                    boxes2, scores2 = self.detect(arr2)
                    det_calls += 1
                    sl2 = _row_slope_deg(boxes2)
                    if len(boxes2) < SCAN_MIN_WORDS_KEPT * len(boxes):
                        scan["used"] = False
                        scan["reason"] = "the crop loses detected words"
                    elif _warp_shears_rows(sl1, sl2):
                        scan["used"] = False
                        scan["reason"] = f"crop shears text rows ({sl2:+.1f} deg vs {sl1:+.1f} deg)"
                    else:
                        rec2 = self.recognise(arr2, boxes2)
                        rec_calls += 1
                        c1, c2 = _mean_conf(rec), _mean_conf(rec2)
                        scan["read_confidence"] = {"whole_photo": round(c1, 4), "crop": round(c2, 4)}
                        if c2 >= c1 + SCAN_MIN_CONF_GAIN:
                            to_source = geo.homography(dst, q)
                            arr, boxes, scores, rec = arr2, boxes2, scores2, rec2
                        else:
                            scan["used"] = False
                            scan["reason"] = "the crop does not read better than the whole photo"
        elif self.use_scanner:
            scan["reason"] = "scanner model file missing"
        scan["passes"] = {"detect": det_calls, "recognise": rec_calls, "page_detect": page_det_calls}
        words = []
        for (x0, y0, x1, y1), sc, (text, conf) in zip(boxes, scores, rec):
            quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            if to_source is not None:
                hq = np.hstack([quad, np.ones((4, 1))]) @ to_source.T
                quad = hq[:, :2] / hq[:, 2:]
            sq = (quad / scale_xy).round(1).tolist()
            words.append({"text": text, "confidence": word_confidence(conf), "detection_score": round(float(sc), 4),
                          "box": [round(float(v), 1) for v in (x0, y0, x1, y1)],
                          "source_quad": sq, "input_quad": sq})
        lines = []
        for ln in group_lines(boxes):
            for w in ln:
                words[w]["line"] = len(lines)
            lbox = [round(v, 1) for v in union(boxes[ln])]
            lquad = _box_to_quad(lbox)
            if to_source is not None:
                hq = np.hstack([lquad, np.ones((4, 1))]) @ to_source.T
                lquad = hq[:, :2] / hq[:, 2:]
            lsq = (lquad / scale_xy).round(1).tolist()
            nonempty_w = [w for w in ln if (words[w]["text"] or "").strip()]
            conf_src = nonempty_w if nonempty_w else ln
            lines.append({"text": " ".join(words[w]["text"].strip() for w in nonempty_w), "words": ln,
                          "box": lbox, "source_quad": lsq, "input_quad": lsq,
                          "confidence": line_confidence([words[w]["confidence"] for w in conf_src])})
        if not retain_empty_lines:
            lines = drop_empty_lines(lines, words)
        text = "\n".join(line["text"] for line in lines)
        extra = {"first_pass_boxes": first_pass, "first_pass_text": first_text} if keep_first_pass else {}
        if keep_page:
            extra["page_image"] = arr
        return {**extra, "text": text, "lines": lines, "words": words,
                "page": {"width": int(arr.shape[1]), "height": int(arr.shape[0]),
                         "is_scanner_crop": bool(scan["used"])},
                "source": {"width": W0, "height": H0},
                "input": {"width": W0, "height": H0},
                "scanner": scan, "models": self.name,
                "seconds": round(time.perf_counter() - t0, 3)}
