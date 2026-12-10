"""Regression tests for WP2 (Agent 2): border-median letterbox, blank-image turn guard, candidate turn
verification, detection-only small-crop padding, tall vertical crop recognition, and opt-in merged-box splitting."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from ocr_scanner import orientation as O  # noqa: E402
from ocr_scanner import pipeline as P  # noqa: E402
from ocr_scanner import scanner as S  # noqa: E402


# ---------------------------------------------------------------- E-02: border fill, blank guard, turn verification

def test_letterbox_uses_border_median_for_light_and_dark_frames():
    light = np.full((60, 240, 3), 245, np.uint8)
    light[20:40, 40:200] = 20
    lb_light = O.letterbox(light, size=64)
    assert lb_light[0, 32].tolist() == [245, 245, 245]

    dark = np.full((60, 240, 3), 18, np.uint8)
    dark[10:50, 20:220] = 235
    lb_dark = O.letterbox(dark, size=64)
    assert lb_dark[0, 32].tolist() == [18, 18, 18]


def test_blank_strip_returns_zero_turn_without_calling_model():
    class FailModel(torch.nn.Module):
        def forward(self, x):
            raise AssertionError("orientation model must not turn a blank image")

    blank = np.full((300, 3000, 3), 245, np.uint8)
    assert O.is_blank(blank) is True
    assert O.predict_k(FailModel(), blank) == (0, 1.0)


def test_verify_turn_accepts_genuine_rotated_label_and_rejects_false_strip_turn():
    # Horizontal bar reads confidently when wide (upright), poorly when tall (rotated 90)
    upright_strip = np.full((80, 260, 3), 250, np.uint8)
    upright_strip[25:55, 20:240] = 20
    rotated_strip = np.ascontiguousarray(np.rot90(upright_strip, 1))

    class StubOcr:
        def detect(self, arr):
            h, w = arr.shape[:2]
            return np.array([[10.0, 10.0, w - 10.0, h - 10.0]], float), np.array([0.9])

        def recognise(self, arr, boxes):
            h, w = arr.shape[:2]
            return [("500mg", 0.92 if w > h else 0.35)]

    acc_false, info_false = O.verify_turn(StubOcr(), upright_strip, 3)
    assert acc_false is False and info_false["score_0"] > info_false["score_k"]

    acc_true, info_true = O.verify_turn(StubOcr(), rotated_strip, 1)
    assert acc_true is True and info_true["score_k"] > info_true["score_0"]


# ---------------------------------------------------------------- E-04: detection-only small-crop padding

def test_detect_pads_small_crop_and_maps_boxes_back_to_original_bounds():
    pipe = object.__new__(P.OcrPipeline)
    seen_shapes = []

    def fake_det(batch):
        arr = batch[0]
        seen_shapes.append(arr.shape[:2])
        ch, cw = arr.shape[:2]
        # Place a detection box spanning the exact embedded 220x116 image inside the 1024x1024 canvas
        ox, oy = (cw - 220) // 2, (ch - 116) // 2
        # Add one box strictly inside and one partially outside to verify clipping
        w1 = [(ox + 20) / cw, (oy + 20) / ch, (ox + 180) / cw, (oy + 90) / ch, 0.95]
        w2 = [(ox - 10) / cw, (oy + 10) / ch, (ox + 30) / cw, (oy + 50) / ch, 0.85]
        w3 = [(ox - 50) / cw, (oy - 50) / ch, (ox - 10) / cw, (oy - 10) / ch, 0.80]  # outside -> clipped empty -> dropped
        return [{"words": np.array([w1, w2, w3], float)}]

    pipe.det = fake_det
    small = np.full((116, 220, 3), 248, np.uint8)
    boxes, scores = pipe.detect(small)
    assert seen_shapes == [(1024, 1024)]
    assert len(boxes) == 2
    assert boxes[0].tolist() == pytest.approx([20.0, 20.0, 180.0, 90.0])
    assert boxes[1].tolist() == pytest.approx([0.0, 10.0, 30.0, 50.0])  # clipped to x0=0

    # Ordinary full page (>= 640 px) is NOT padded
    seen_shapes.clear()
    pipe.det = lambda batch: (seen_shapes.append(batch[0].shape[:2]) or [{"words": np.array([[0.1, 0.1, 0.5, 0.2, 0.9]])}])
    full = np.full((800, 1000, 3), 255, np.uint8)
    pipe.detect(full)
    assert seen_shapes == [(800, 1000)]


# ---------------------------------------------------------------- E-11: vertical tall low-conf crops vs upright controls

def test_recognise_reads_tall_low_confidence_crop_rotated_and_keeps_upright_controls():
    pipe = object.__new__(P.OcrPipeline)
    img = np.full((300, 300, 3), 250, np.uint8)
    # Box 0: tall vertical crop (200x40), Box 1: upright 'I' (44x16) with high upright conf
    boxes = np.array([[20, 20, 60, 220], [120, 20, 136, 64]], float)

    calls = []

    def fake_rec(crops):
        calls.append([c.shape[:2] for c in crops])
        out = []
        for c in crops:
            h, w = c.shape[:2]
            if h == 200 and w == 40:
                out.append(("", 0.20))  # upright failed on vertical text
            elif h == 40 and w == 200:
                out.append(("LOT12345", 0.94))  # rotated succeeded
            elif h == 44 and w == 16:
                out.append(("I", 0.95))  # upright 'I' stays untouched
            else:
                out.append(("-", 0.40))
        return out

    pipe.rec = fake_rec
    recs = pipe.recognise(img, boxes)
    assert recs[0] == ("LOT12345", 0.94)
    assert recs[1] == ("I", 0.95)
    assert len(calls) == 2 and len(calls[1]) == 2  # only box 0 was tried at +/-90 deg


# ---------------------------------------------------------------- E-12: opt-in wide merged-box splitting

def test_split_merged_boxes_splits_wide_whitespace_gap_and_preserves_decimals_and_words():
    # Render "PARACETAMOL   500" with a clear whitespace gap, plus "12.50" and "10/04/2026"
    im = Image.new("RGB", (600, 180), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=28)
    draw.text((20, 20), "PARACETAMOL  500", fill=(0, 0, 0), font=font)
    draw.text((20, 80), "12.50", fill=(0, 0, 0), font=font)
    draw.text((200, 80), "2026-04-10", fill=(0, 0, 0), font=font)
    arr = np.asarray(im)

    b_merged = draw.textbbox((20, 20), "PARACETAMOL  500", font=font)
    b_dec = draw.textbbox((20, 80), "12.50", font=font)
    b_date = draw.textbbox((200, 80), "2026-04-10", font=font)
    boxes = np.array([b_merged, b_dec, b_date], float)
    scores = np.array([0.9, 0.9, 0.9], float)

    out_b, out_s = P.split_merged_boxes(arr, boxes, scores)
    assert len(out_b) == 4  # "PARACETAMOL  500" split into 2; "12.50" and "2026-04-10" untouched
    assert np.allclose(out_b[-2], b_dec)
    assert np.allclose(out_b[-1], b_date)


def test_verify_turn_disables_vertical_rescue_and_checks_opposite_odd_axis():
    """verify_turn must disable vertical-box rescue on k=0 and check (k+2)%4 when an odd turn is upside down."""
    flags_seen = []

    class _StubPipe:
        def detect(self, img):
            return np.array([[10.0, 10.0, 40.0, 90.0]]), np.array([0.9])

        def recognise(self, img, boxes, *, read_vertical=True):
            flags_seen.append(read_vertical)
            # Mark orientation via top-left pixel value: 0 = original, 3 = upside down, 1 = upright
            tag = int(img[0, 0, 0])
            if tag == 10:  # original (k=0)
                return [("X", 0.55)]
            if tag == 20:  # k=3 (upside down)
                return [("X", 0.50)]
            return [("OK", 0.92)]  # k=1 (upright)

    # Encode orientation tag in corners so rot90 places distinct values at (0, 0):
    # original (0,0)=10; upright(img, 3)=rot90(img,-3)=rot90(img,1) puts (0,-1) at (0,0) -> 20;
    # upright(img, 1)=rot90(img,-1) puts (-1,0) at (0,0) -> 30.
    img = np.zeros((100, 60, 3), dtype=np.uint8)
    img[0, 0, :] = 10
    img[0, -1, :] = 20
    img[-1, 0, :] = 30

    accept, info = O.verify_turn(_StubPipe(), img, k=3)
    assert accept is True
    assert info["candidate_k"] == 3
    assert info["chosen_k"] == 1
    assert flags_seen and all(f is False for f in flags_seen)

