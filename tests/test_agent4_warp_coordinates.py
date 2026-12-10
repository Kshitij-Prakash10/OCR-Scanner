"""Regression tests for WP4 (Agent 4): warp acceptance (row-shear rejection without breaking good perspective
warps), pass/call-count tracking, exact per-axis scaling, invertible EXIF->upright->deskew->resize->warp
coordinate chain, poly_mask pixel-centre mode, and bounded-memory infer.scan fallback."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageOps

from ocr_scanner.page import geometry as geo
from ocr_scanner.page import infer


# ---------------------------------------------------------------- B-08: poly_mask vs _raster

def test_poly_mask_default_preserved_and_pixel_centers_matches_exact_coverage():
    q_rect = np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]], float)
    # Default PIL mode preserved for model-calibrated scanner_real.joblib threshold (0.60)
    assert geo.poly_mask(q_rect, 4, 4, ss=1).sum() == pytest.approx(9.0)
    # Opt-in analytical pixel_centers=True gives exact continuous [1,3)x[1,3) coverage (4.0 pixels)
    exact_ss1 = geo.poly_mask(q_rect, 4, 4, ss=1, pixel_centers=True)
    assert exact_ss1.sum() == pytest.approx(4.0)
    assert exact_ss1[1:3, 1:3].min() == pytest.approx(1.0)
    assert exact_ss1[0, :].max() == 0.0 and exact_ss1[3, :].max() == 0.0

    # Half-pixel shifted [0.5, 2.5)x[0.5, 2.5) with ss=4 has exact fractional coverage (0.25 corners, 0.5 edges, 1.0 center)
    q_half = np.array([[0.5, 0.5], [2.5, 0.5], [2.5, 2.5], [0.5, 2.5]], float)
    frac = geo.poly_mask(q_half, 4, 4, ss=4, pixel_centers=True)
    assert frac[0, 0] == pytest.approx(0.25)
    assert frac[0, 1] == pytest.approx(0.50)
    assert frac[1, 1] == pytest.approx(1.00)
    assert frac.sum() == pytest.approx(4.0)


# ---------------------------------------------------------------- B-09 & B-10: per-axis scale & bounded fallback

def test_refine_image_returns_exact_per_axis_scale_vector():
    im = Image.new("RGB", (4231, 3173), "white")
    a, s_xy = infer._refine_image(im)
    h_s, w_s = a.shape[:2]
    assert s_xy.shape == (2,)
    assert s_xy[0] == pytest.approx(w_s / 4231.0)
    assert s_xy[1] == pytest.approx(h_s / 3173.0)


def test_infer_scan_harmonizes_bounded_memory_fallback_size_across_all_fallback_paths(monkeypatch, tmp_path):
    big = Image.new("RGB", (4231, 3173), "white")

    # 1. Model unavailable
    monkeypatch.setattr(infer, "load_model", lambda path=None: None)
    r_nomodel = infer.scan(big, "gray")
    assert r_nomodel["method"] == "fallback" and r_nomodel["page_found"] is False
    assert r_nomodel["image"].size == (2400, 1800)  # round(4231 * 2400/4231), round(3173 * 2400/4231)
    assert r_nomodel["corners"] == [[0.0, 0.0], [4231.0, 0.0], [4231.0, 3173.0], [0.0, 3173.0]]

    # 2. No page found
    monkeypatch.setattr(infer, "load_model", lambda path=None: {"model_version": "stub"})
    monkeypatch.setattr(infer, "detect", lambda img, m: {
        "page_found": False, "confidence": 0.1,
        "corners": np.array([[0, 0], [img.size[0], 0], [img.size[0], img.size[1]], [0, img.size[1]]], float),
    })
    r_nopage = infer.scan(big, "gray")
    assert r_nopage["image"].size == (2400, 1800)
    assert r_nopage["corners"] == [[0.0, 0.0], [4231.0, 0.0], [4231.0, 3173.0], [0.0, 3173.0]]

    # 3. Exception during detect
    def boom(img, m):
        raise RuntimeError("boom")

    monkeypatch.setattr(infer, "detect", boom)
    r_err = infer.scan(big, "gray")
    assert r_err["method"] == "fallback" and r_err["image"].size == (2400, 1800)
    assert r_err["corners"] == [[0.0, 0.0], [4231.0, 0.0], [4231.0, 3173.0], [0.0, 3173.0]]


# ---------------------------------------------------------------- E-07 & E-13: row-shear rejection & call counts

def test_warp_precheck_rejects_cord_035_shearing_quad_before_second_pass(monkeypatch):
    pytest.importorskip("torch")
    from ocr_scanner import pipeline

    # Flat rows on 864x1296 receipt (cord_test_035 first-pass geometry)
    flat_boxes = np.array([
        [163.7, 469.5, 183.9, 503.7], [196.6, 470.8, 275.1, 501.2], [289.0, 470.8, 366.2, 501.2], [634.5, 468.3, 728.2, 502.5],
        [165.0, 507.5, 183.9, 543.0], [197.9, 510.0, 290.2, 539.2], [305.4, 510.0, 381.4, 540.4], [633.2, 507.5, 726.9, 541.7],
        [197.9, 659.4, 340.9, 705.0], [533.2, 649.3, 737.0, 706.2],
        [180.1, 708.8, 248.5, 739.1], [623.1, 705.0, 743.3, 739.1],
    ], float)
    shearing_quad = np.array([[60.7, 6.4], [845.9, 50.9], [810.2, 1114.2], [14.8, 991.5]], float)

    pipe = object.__new__(pipeline.OcrPipeline)
    pipe.use_scanner = True
    pipe.scanner_model = {"stub": True}
    pipe.name = {"detector": "fake", "recogniser": "fake"}
    det_n, rec_n = [0], [0]

    def fake_detect(arr):
        det_n[0] += 1
        return flat_boxes.copy(), np.full(len(flat_boxes), 0.9)

    def fake_rec(arr, boxes):
        rec_n[0] += 1
        return [(f"w{i}", 0.92) for i in range(len(boxes))]

    pipe.detect = fake_detect
    pipe.recognise = fake_rec
    monkeypatch.setattr(infer, "detect", lambda img, m: {
        "page_found": True, "confidence": 0.70, "corners": shearing_quad
    })

    res = pipe.run(Image.new("RGB", (864, 1296), "white"))
    assert res["scanner"]["used"] is False
    assert "shears text rows" in res["scanner"]["reason"]
    # Rejected before running the expensive second detect/recognise pass!
    assert det_n[0] == 1 and rec_n[0] == 1
    assert res["scanner"]["passes"] == {"detect": 1, "recognise": 1, "page_detect": 1}


def test_warp_accepts_good_perspective_flattening_and_tracks_passes(monkeypatch):
    pytest.importorskip("torch")
    from ocr_scanner import pipeline

    # Genuine perspective-tilted page (+4.5 deg rows flattened to 0 deg by quad)
    q = np.array([[260.0, 140.0], [920.0, 195.0], [1060.0, 1180.0], [130.0, 1120.0]], float)
    pw, ph = geo.output_size(q)
    H_flat_to_photo = geo.homography(np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float), q)
    # Create flat boxes in warped space, project into photo space so pass-1 is perspective-tilted
    flat_boxes = np.array([
        [60, 100, 180, 130], [200, 100, 340, 130], [500, 100, 620, 130],
        [60, 180, 180, 210], [200, 180, 340, 210], [500, 180, 620, 210],
        [60, 260, 180, 290], [200, 260, 340, 290], [500, 260, 620, 290],
    ], float)
    photo_boxes = pipeline._project_boxes_homography(flat_boxes, H_flat_to_photo)

    pipe = object.__new__(pipeline.OcrPipeline)
    pipe.use_scanner = True
    pipe.scanner_model = {"stub": True}
    pipe.name = {"detector": "fake", "recogniser": "fake"}
    call = [0]

    def fake_detect(arr):
        call[0] += 1
        if call[0] == 1:
            return photo_boxes.copy(), np.full(len(photo_boxes), 0.9)
        return flat_boxes.copy(), np.full(len(flat_boxes), 0.95)

    def fake_rec(arr, boxes):
        conf = 0.84 if call[0] == 1 else 0.93
        return [(f"w{i}", conf) for i in range(len(boxes))]

    pipe.detect = fake_detect
    pipe.recognise = fake_rec
    monkeypatch.setattr(infer, "detect", lambda img, m: {
        "page_found": True, "confidence": 0.96, "corners": q
    })

    res = pipe.run(Image.new("RGB", (1200, 1320), "white"))
    assert res["scanner"]["used"] is True
    assert res["page"]["is_scanner_crop"] is True
    assert res["scanner"]["passes"] == {"detect": 2, "recognise": 2, "page_detect": 1}


# ---------------------------------------------------------------- E-14 / A-03 / A-04 / B-01 / B-03: invertible chain

@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("angle", [0.0, -6.5, 9.0])
def test_invertible_coordinate_chain_recovers_known_landmark_on_odd_dims(k, angle):
    pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from ocr_scanner import orientation as O
    from ocr_scanner import pipeline

    W_in, H_in = 531, 377
    true_xy = np.array([113.5, 241.5])
    base = np.zeros((H_in, W_in, 3), np.uint8)
    base[239:244, 111:116] = 255

    steps = []
    cur = base
    if k:
        steps.append({"op": "upright", "k": k, "w": cur.shape[1], "h": cur.shape[0]})
        cur = O.upright(cur, k)
    if angle != 0.0:
        steps.append({"op": "rotate", "angle": angle, "w": cur.shape[1], "h": cur.shape[0]})
        cur = O.rotate(cur, angle)
    hs, ws = cur.shape[:2]
    ww, hw = max(1, round(ws * 0.73)), max(1, round(hs * 0.73))
    sx, sy = ww / ws, hw / hs
    w_im = Image.fromarray(cur).resize((ww, hw), Image.BOX)
    q = np.array([[12.0, 18.0], [ww - 15.0, 9.0], [ww - 8.0, hw - 14.0], [20.0, hw - 11.0]], float)
    flat = geo.warp(w_im, q)
    pw, ph = flat.size
    f_arr = np.asarray(flat).mean(2)
    ys, xs = np.nonzero(f_arr > 80)
    w_vals = f_arr[ys, xs]
    cx_p = float((xs * w_vals).sum() / w_vals.sum() + 0.5)
    cy_p = float((ys * w_vals).sum() / w_vals.sum() + 0.5)

    H_to_work = geo.homography(np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float), q)
    hp = np.array([[cx_p, cy_p, 1.0]]) @ H_to_work.T
    pt_work = hp[:, :2] / hp[:, 2:]
    pt_src = pt_work / np.array([[sx, sy]])
    pt_in = pipeline.map_source_to_input(pt_src, steps)[0]
    assert np.linalg.norm(pt_in - true_xy) < 1.0


def test_scanner_180_flip_reuses_page_scanner_detection_and_maps_input_quad(monkeypatch):
    pytest.importorskip("torch")
    from ocr_scanner import orientation as O
    from ocr_scanner import pipeline, scanner as S

    # Construct a real OcrPipeline with stub detect/recognise and stub page_scanner
    pipe = object.__new__(pipeline.OcrPipeline)
    pipe.use_scanner = True
    pipe.scanner_model = {"stub": True}
    pipe.name = {"detector": "fake", "recogniser": "fake"}
    page_det_calls = [0]

    def fake_page_detect(img, m):
        page_det_calls[0] += 1
        return {"page_found": False, "confidence": 0.2,
                "corners": np.array([[0, 0], [img.size[0], 0], [img.size[0], img.size[1]], [0, img.size[1]]], float)}

    monkeypatch.setattr(infer, "detect", fake_page_detect)
    pipe.detect = lambda arr: (np.array([[20.0, 30.0, 120.0, 60.0]], float), np.array([0.9]))
    pipe.recognise = lambda arr, b: [("HELLO", 0.9)]
    pipe.rec = lambda crops: [("HELLO", 0.9)]

    sc = object.__new__(S.Scanner)
    sc.ocr = pipe
    sc.orient = object()
    sc.do_deskew = False
    sc.flip_check = True
    sc.clf = None
    sc.hw = None
    sc.postcorrect = False
    sc.mask_neighbours = False
    sc.flag_misread_digits = True

    monkeypatch.setattr(O, "predict_k", lambda m, img: (1, 0.99))
    monkeypatch.setattr(O, "flip_margin", lambda rec, page, boxes: (-0.5, 1))

    # Input 320 x 480; after k=1 -> 480 x 320; after 180 flip -> 480 x 320 (net k=3)
    res = sc.run(Image.new("RGB", (320, 480), "white"))
    assert res["preprocessing"]["quarter_turns"] == 3
    assert page_det_calls[0] == 1  # flip reused scanner_hint without re-running page detector!
    assert res["input"] == {"width": 320, "height": 480}
    assert res["source"] == {"width": 480, "height": 320}
    iq = np.asarray(res["words"][0]["input_quad"], float)
    assert iq[:, 0].min() >= 0 and iq[:, 0].max() <= 320
    assert iq[:, 1].min() >= 0 and iq[:, 1].max() <= 480


def test_exif_mirrored_input_transpose_matches_input_frame():
    # EXIF orientation 2 (horizontal mirror) transposed before pipeline gives consistent input frame
    im = Image.new("RGB", (100, 60), "white")
    im.putpixel((10, 15), (0, 0, 0))
    exif = im.getexif()
    exif[274] = 2  # FLIP_LEFT_RIGHT
    im.info["exif"] = exif.tobytes()
    t = ImageOps.exif_transpose(im)
    assert t.size == (100, 60)
    assert t.getpixel((89, 15)) == (0, 0, 0)
