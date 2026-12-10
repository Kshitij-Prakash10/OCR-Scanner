"""Page orientation (0 / 90 / 180 / 270 degrees) and small-angle deskew.

Orientation: a MobileNetV3-small classifier on the whole page (docTR's pretrained page-orientation
model, fine-tuned here on rotated printed and handwriting pages). Class k means the page has been
turned k quarter-turns counter-clockwise from upright; `upright()` turns it back.

Deskew: a projection-profile search. The page is binarised and rotated by trial angles within
+/- MAX_SKEW degrees; text lines are horizontal when the row sums are most uneven.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch

from ocr_scanner.common import CKPT_DIR, ROOT  # noqa: F401  (ROOT: kept importable)

ORIENT_ARCH = "mobilenet_v3_small_page_orientation"
ORIENT_CKPT = os.path.join(CKPT_DIR, "orientation_v1", "orientation.pt")
SIZE = 512  # px, square input (the pretrained model's size)
MEAN, STD = (0.694, 0.695, 0.693), (0.299, 0.296, 0.301)  # docTR's normalisation for this model
DOCTR_CLASSES = [0, -90, 180, 90]  # docTR's output order, angles clockwise-positive: its -90 is our k=1
MAX_SKEW = 15.0  # degrees
MIN_SKEW = 0.5  # smaller estimated angles are left alone
SKEW_MIN_GAIN = 1.08  # the profile must be this much sharper than at 0 degrees to rotate
FLIP_WORDS = 48  # largest word boxes used by the 180-degree check
FLIP_MARGIN = 0.10  # flip when crops read this much more confidently upside down (chosen on val)


def load_orient(ckpt: str | None = ORIENT_CKPT):
    """The classifier with outputs reordered to k = 0..3 quarter-turns counter-clockwise."""
    if not ckpt or not os.path.isfile(ckpt):
        raise FileNotFoundError(f"orientation checkpoint not found: {ckpt}")
    from doctr.models import classification
    # built empty (no docTR or backbone download) and filled strictly from our local checkpoint
    model = getattr(classification, ORIENT_ARCH)(pretrained=False, pretrained_backbone=False)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state, strict=True)
    return model.eval()


def border_color(img: np.ndarray) -> np.ndarray:
    """Median RGB colour along the 1-pixel outer border of img."""
    ring = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]], axis=0)
    return np.median(ring, axis=0).astype(np.uint8)


def is_blank(img: np.ndarray) -> bool:
    """True when an image has effectively no ink/contrast, so there is no evidence for a rotation."""
    if img is None or img.size == 0:
        return True
    g = img.mean(2) if img.ndim == 3 else img.astype(np.float32)
    hi = float(np.percentile(g, 99.5))
    lo = float(np.percentile(g, 0.5))
    return (hi - lo) < 12.0


def letterbox(img: np.ndarray, size: int = SIZE, fill: str | int | tuple[int, int, int] = "border") -> np.ndarray:
    """Resize keeping the aspect ratio and pad symmetrically to size x size.

    fill="border" (default) pads with the image's border-median colour so narrow white strips are not
    framed in black; pass fill=0 for black padding."""
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("image width and height must be positive")
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    if fill == "border":
        out = np.empty((size, size, 3), np.uint8)
        out[:] = border_color(img)
    else:
        out = np.full((size, size, 3), fill, np.uint8)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out


def to_tensor(imgs: list[np.ndarray]) -> torch.Tensor:
    x = np.stack(imgs).astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def logits_k(model, x: torch.Tensor) -> torch.Tensor:
    """Model outputs reordered from docTR's class order to k = 0, 1, 2, 3 (0, 90, 180, 270 CCW)."""
    out = model(x)
    order = [DOCTR_CLASSES.index(a) for a in (0, -90, 180, 90)]  # docTR counts clockwise
    return out[:, order]


@torch.no_grad()
def predict_k(model, img: np.ndarray) -> tuple[int, float]:
    """(k, confidence): the page was turned k quarter-turns counter-clockwise from upright."""
    if is_blank(img):
        return 0, 1.0
    p = torch.softmax(logits_k(model, to_tensor([letterbox(img)])), 1)[0]
    k = int(p.argmax())
    return k, float(p[k])


def _sample_read_score(ocr_pipe, img: np.ndarray) -> tuple[float, int]:
    boxes, _ = ocr_pipe.detect(img)
    if not len(boxes):
        return 0.0, 0
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    sel = boxes[np.argsort(-area)[:FLIP_WORDS]]
    try:
        rec = ocr_pipe.recognise(img, sel, read_vertical=False)
    except TypeError:
        rec = ocr_pipe.recognise(img, sel)
    if not rec:
        return 0.0, 0
    return float(np.mean([c for _, c in rec])), len(rec)


def verify_turn(ocr_pipe, img: np.ndarray, k: int, margin: float = 0.02) -> tuple[bool, dict]:
    """Verify a proposed nonzero quarter-turn k on uncertain/sparse inputs by comparing bounded OCR
    recognition confidence on original (k=0) vs candidate upright(img, k).

    When k proposes an axis change (k in (1, 3)) and k alone does not beat k=0 (for example when the
    classifier identified the rotated axis but picked the 180-degree opposite direction), also check
    (k + 2) % 4 so a 180-degree ambiguity does not veto a genuine 90-degree rotation."""
    if not (k % 4):
        return False, {"candidate_k": 0, "chosen_k": 0, "accepted": False}
    s0, n0 = _sample_read_score(ocr_pipe, img)
    sk, nk = _sample_read_score(ocr_pipe, upright(img, k))
    chosen_k = int(k)
    best_s, best_n = sk, nk
    accept = bool(nk > 0 and (n0 == 0 or sk > s0 + margin))
    if not accept and (k % 2 == 1):
        k_opp = (k + 2) % 4
        so, no = _sample_read_score(ocr_pipe, upright(img, k_opp))
        if no > 0 and (n0 == 0 or so > s0 + margin) and so > best_s:
            chosen_k, best_s, best_n = int(k_opp), so, no
            accept = True
    return accept, {
        "candidate_k": int(k),
        "chosen_k": chosen_k if accept else 0,
        "score_0": round(s0, 4),
        "crops_0": int(n0),
        "score_k": round(best_s, 4),
        "crops_k": int(best_n),
        "accepted": accept,
    }


def upright(img: np.ndarray, k: int) -> np.ndarray:
    """Undo k counter-clockwise quarter-turns."""
    return np.ascontiguousarray(np.rot90(img, -k)) if k % 4 else img


def _profile_score(binary: np.ndarray, angle: float) -> float:
    h, w = binary.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rows = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1).astype(np.float64)
    return float(((rows[1:] - rows[:-1]) ** 2).sum())


def estimate_skew(img: np.ndarray) -> tuple[float, float]:
    """(angle in degrees, gain). Rotating the page by `angle` (counter-clockwise positive, as
    cv2.getRotationMatrix2D) makes its text lines horizontal; gain is how much sharper the row
    profile is at that angle than at 0."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    s = 700 / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    zero = _profile_score(b, 0.0)
    best, best_s = 0.0, zero
    for step, span in ((1.0, MAX_SKEW), (0.25, 1.0)):
        for a in np.arange(best - span, best + span + 1e-6, step):
            if abs(a) > MAX_SKEW:
                continue
            sc = _profile_score(b, float(a))
            if sc > best_s:
                best, best_s = float(a), sc
    return best, best_s / max(zero, 1e-9)


def deskew(img: np.ndarray) -> tuple[np.ndarray, float]:
    """(page, angle applied). The page is rotated only when the estimate is clear and not tiny."""
    angle, gain = estimate_skew(img)
    if abs(angle) < MIN_SKEW or gain < SKEW_MIN_GAIN:
        return img, 0.0
    return rotate(img, angle), angle


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate about the centre by angle degrees (counter-clockwise), growing the canvas; edges replicated."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def flip_margin(rec, img: np.ndarray, boxes: np.ndarray) -> tuple[float, int]:
    """(mean recogniser confidence as-is minus turned 180 degrees, number of crops used).

    The classifier never confuses the 90-degree axis on validation; all its errors are 180-degree
    flips. A word recogniser reads upright crops far more confidently than upside-down ones, so a
    clearly negative value means the page is still upside down. rec is a docTR recognition predictor.
    """
    if not len(boxes):
        return 0.0, 0
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    sel = boxes[np.argsort(-area)[:FLIP_WORDS]]
    crops = [img[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] for x0, y0, x1, y1 in sel]
    c0 = np.mean([c for _, c in rec(crops)])
    c2 = np.mean([c for _, c in rec([np.ascontiguousarray(c[::-1, ::-1]) for c in crops])])
    return float(c0 - c2), len(crops)
