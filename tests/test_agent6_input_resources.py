"""Tests for Work Package 6: input conversion (to_rgb, to_rgb8, La, NaN/Inf/negatives/zeros),
zero-dimension validation, HandwritingReader.read(prep=False) normalization & KV cache,
static immutable FEATURE_NAMES, thread-safe upload decompression-bomb handling, and page logger capture."""
from __future__ import annotations

import io
import logging
import os
import threading
import warnings

import joblib
import numpy as np
import pytest
from PIL import Image

from ocr_scanner.page import convert, features, infer


# ---------------------------------------------------------------- F-06 & B-05: to_rgb8 / to_rgb sanitization & scaling

def test_to_rgb8_representative_nonnegative_ranges_without_runtime_warnings():
    """F [0,1], F [0,255], F >255, I [0,255], I [0,65535], I >65535, and I;16 keep full-scale conventions."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # F [0, 1]
        im_f01 = Image.fromarray(np.array([[0.0, 0.25, 0.5, 1.0]], dtype=np.float32))
        assert im_f01.mode == "F"
        out_f01 = np.asarray(convert.to_rgb8(im_f01))[0, :, 0].tolist()
        assert out_f01 == [0, 64, 128, 255]

        # F [0, 255]
        im_f255 = Image.fromarray(np.array([[0.0, 50.0, 128.0, 255.0]], dtype=np.float32))
        out_f255 = np.asarray(convert.to_rgb8(im_f255))[0, :, 0].tolist()
        assert out_f255 == [0, 50, 128, 255]

        # F > 255
        im_f1000 = Image.fromarray(np.array([[0.0, 500.0, 1000.0]], dtype=np.float32))
        out_f1000 = np.asarray(convert.to_rgb8(im_f1000))[0, :, 0].tolist()
        assert out_f1000 == [0, 128, 255]

        # I [0, 255]
        im_i8 = Image.fromarray(np.array([[0, 64, 128, 255]], dtype=np.int32))
        assert im_i8.mode == "I"
        assert np.asarray(convert.to_rgb8(im_i8))[0, :, 0].tolist() == [0, 64, 128, 255]

        # I [0, 65535]
        im_i16 = Image.fromarray(np.array([[0, 2570, 32768, 65535]], dtype=np.int32))
        assert np.asarray(convert.to_rgb8(im_i16))[0, :, 0].tolist() == [0, 10, 128, 255]

        # I > 65535
        im_iwide = Image.fromarray(np.array([[0, 50000, 100000]], dtype=np.int32))
        assert np.asarray(convert.to_rgb8(im_iwide))[0, :, 0].tolist() == [0, 128, 255]

        # I;16 [0, 65535]
        im_u16 = Image.fromarray(np.array([[0, 2570, 32768, 65535]], dtype=np.uint16))
        assert im_u16.mode.startswith("I;16")
        assert np.asarray(convert.to_rgb8(im_u16))[0, :, 0].tolist() == [0, 10, 128, 255]


def test_to_rgb8_zeros_nonfinite_and_mixed_finite_nonfinite_keep_contrast():
    """All-zero, all-nonfinite, and mixed finite + NaN/+Inf/-Inf inputs emit no RuntimeWarning and keep contrast."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # All zeros across F, I, I;16 (top == 0 -> full = 1.0, never 0 / 0)
        for arr in (
            np.zeros((3, 4), dtype=np.float32),
            np.zeros((3, 4), dtype=np.int32),
            np.zeros((3, 4), dtype=np.uint16),
        ):
            out = np.asarray(convert.to_rgb8(Image.fromarray(arr)))
            assert out.shape == (3, 4, 3) and out.dtype == np.uint8 and np.all(out == 0)

        # All nonfinite: NaN, +Inf, -Inf, and mixtures
        for vals in (
            [np.nan, np.nan, np.nan],
            [np.inf, np.inf, np.inf],
            [-np.inf, -np.inf, -np.inf],
            [np.nan, np.inf, -np.inf],
        ):
            im = Image.fromarray(np.array([vals], dtype=np.float32))
            for fn in (convert.to_rgb, convert.to_rgb8):
                out = np.asarray(fn(im))
                assert out.shape == (1, 3, 3) and out.dtype == np.uint8 and np.all(out == 0)

        # Mixture of F [0, 1] finite intensities + NaN / +Inf / -Inf
        mix01 = Image.fromarray(np.array([[0.2, 0.6, 1.0, np.nan, np.inf, -np.inf]], dtype=np.float32))
        g01 = np.asarray(convert.to_rgb8(mix01))[0, :, 0].tolist()
        assert g01 == [51, 153, 255, 0, 0, 0]
        assert g01[0] < g01[1] < g01[2]

        # Mixture of F [0, 255] finite intensities + NaN / +Inf / -Inf
        mix255 = Image.fromarray(np.array([[30.0, 140.0, 240.0, np.nan, np.inf, -np.inf]], dtype=np.float32))
        g255 = np.asarray(convert.to_rgb8(mix255))[0, :, 0].tolist()
        assert g255 == [30, 140, 240, 0, 0, 0]
        assert g255[0] < g255[1] < g255[2]

        # Mixture of negative + positive finite intensities + NaN / +Inf / -Inf
        mix_neg = Image.fromarray(np.array([[-10.0, -5.0, 10.0, np.nan, np.inf, -np.inf]], dtype=np.float32))
        g_neg = np.asarray(convert.to_rgb8(mix_neg))[0, :, 0].tolist()
        assert g_neg == [0, 64, 255, 128, 128, 128]
        assert g_neg[0] < g_neg[1] < g_neg[2]


def test_to_rgb8_shifts_negative_gradients_in_float_and_int32():
    """Negative I and F arrays shift lo to black instead of clamping every negative value to 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        f_grad = Image.fromarray(np.array([[-1.0, -0.5, 0.0, 0.5, 1.0]], dtype=np.float32))
        assert np.asarray(convert.to_rgb8(f_grad))[0, :, 0].tolist() == [0, 64, 128, 191, 255]

        # Small negative span (< 1.0): denominator clamps at 1.0, matching to_rgb
        f_small_neg = Image.fromarray(np.array([[-0.5, -0.25, 0.0]], dtype=np.float32))
        assert np.asarray(convert.to_rgb8(f_small_neg))[0, :, 0].tolist() == [0, 64, 128]
        assert np.array_equal(np.asarray(convert.to_rgb8(f_small_neg)), np.asarray(convert.to_rgb(f_small_neg)))

        i_grad = Image.fromarray(np.array([[-200, -100, 0, 100, 200]], dtype=np.int32))
        assert np.asarray(convert.to_rgb8(i_grad))[0, :, 0].tolist() == [0, 64, 128, 191, 255]


@pytest.mark.parametrize("size", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA", "LA", "La", "I;16", "I", "F"])
def test_converters_handle_empty_zero_dimension_images(size, mode):
    im = Image.frombytes("La", size, b"") if mode == "La" else Image.new(mode, size)
    for fn in (convert.to_rgb, convert.to_rgb8):
        out = fn(im)
        assert out.mode == "RGB" and out.size == size


# ---------------------------------------------------------------- B-06 & B-07: I;16 linear scaling & premultiplied La

def test_16bit_linear_scaling_preserves_dark_scenes_and_locality():
    """B-06: I;16 uses fixed 65535.0 full scale so dark scenes stay dark and a single bright pixel causes no jump."""
    dark = Image.fromarray(np.full((8, 8), 300, dtype=np.uint16))
    for fn in (convert.to_rgb, convert.to_rgb8):
        assert np.asarray(fn(dark))[0, 0, 0] == 1

    low12 = np.linspace(0, 4095, 64).astype(np.uint16).reshape(8, 8)
    low12_hot = low12.copy()
    low12_hot[0, 0] = 65535
    for fn in (convert.to_rgb, convert.to_rgb8):
        a = np.asarray(fn(Image.fromarray(low12)), dtype=int)
        b = np.asarray(fn(Image.fromarray(low12_hot)), dtype=int)
        diff = np.abs(a - b)
        diff[0, 0] = 0
        assert diff.max() == 0


def test_premultiplied_la_mode_through_to_rgb_to_rgb8_and_infer_scan():
    """B-07: Premultiplied mode 'La' with alpha=0, 32, 128, 255 unpremultiplies cleanly and works in infer.scan."""
    # Pixels:
    # (0, 0): L_pre=50, alpha=0   -> explicit alpha==0 -> unpre L=0, alpha=0 -> white (255)
    # (0, 1): L_pre=16, alpha=32  -> unpre L=128, alpha=32 (w=0.5) -> 255 + (128-255)*0.5 = 191.5 -> 192
    # (0, 2): L_pre=20, alpha=128 -> unpre L=40, alpha=128 (w=1.0) -> 40
    # (0, 3): L_pre=200, alpha=255 -> unpre L=200, alpha=255 (w=1.0) -> 200
    raw = np.array([[[50, 0], [16, 32], [20, 128], [200, 255]]], dtype=np.uint8)
    im_la = Image.frombytes("La", (4, 1), raw.tobytes())
    assert im_la.mode == "La" and convert.has_alpha(im_la)

    expected_la = Image.fromarray(np.array([[[0, 0], [128, 32], [40, 128], [200, 255]]], dtype=np.uint8))
    expected_rgb = np.asarray(convert.to_rgb(expected_la))

    for fn in (convert.alpha_to_rgb, convert.to_rgb, convert.to_rgb8):
        out = fn(im_la)
        assert out.mode == "RGB" and out.size == (4, 1)
        got = np.asarray(out)
        assert np.array_equal(got, expected_rgb)
        assert got[0, :, 0].tolist() == [255, 192, 40, 200]

    # Larger La image through page.infer.scan across all output modes
    page_la = np.zeros((80, 120, 2), dtype=np.uint8)
    page_la[:, :] = [0, 0]  # transparent border -> white
    page_la[10:70, 15:105] = [120, 128]  # unpre L = round(120*255/128) = 239, alpha=128
    page_la[30:40, 25:95] = [20, 255]  # dark stroke, alpha=255
    im_page_la = Image.frombytes("La", (120, 80), page_la.tobytes())
    for scan_mode in ("gray", "color", "bw"):
        res = infer.scan(im_page_la, scan_mode)
        assert res["method"] in ("ml", "fallback") and isinstance(res["image"], Image.Image)


# ---------------------------------------------------------------- A-12: Zero width/height validation

@pytest.mark.parametrize("size", [(0, 0), (0, 12), (12, 0)])
def test_zero_dimension_images_raise_value_error_everywhere(size):
    from ocr_scanner import orientation as O
    from ocr_scanner.pipeline import OcrPipeline
    from ocr_scanner.scanner import Scanner

    im = Image.new("RGB", size)

    # 1. page.infer.scan
    with pytest.raises(ValueError, match="image width and height must be positive"):
        infer.scan(im, "gray")

    # 2. orientation.letterbox
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="image width and height must be positive"):
        O.letterbox(arr)

    # 3. OcrPipeline.run (ensure validation triggers before detect/recognise)
    pipe = object.__new__(OcrPipeline)
    pipe.use_scanner, pipe.scanner_model, pipe.name = False, None, "stub"
    pipe.detect = lambda *a, **k: (_ for _ in ()).throw(AssertionError("detect should not run on 0-dim image"))
    with pytest.raises(ValueError, match="image width and height must be positive"):
        pipe.run(im)

    # 4. Scanner.run (ensure validation triggers before orient/ocr.run)
    sc = object.__new__(Scanner)
    sc.orient = object()
    sc.ocr = pipe
    with pytest.raises(ValueError, match="image width and height must be positive"):
        sc.run(im)


# ---------------------------------------------------------------- F-11 & A-10: HandwritingReader.read normalization & cache

def _stub_handwriting_reader():
    torch = pytest.importorskip("torch")
    from ocr_scanner.handwriting import HandwritingReader

    seen_batches: list[list[Image.Image]] = []
    generate_kwargs: list[dict] = []
    counter = [0]

    class Gen:
        def __init__(self, n):
            self.sequences = torch.ones((n, 3), dtype=torch.long)
            self.scores = [torch.zeros((n, 5)), torch.zeros((n, 5))]

    class FakeModel:
        def generate(self, px, **kw):
            generate_kwargs.append(kw)
            return Gen(px.shape[0])

        def compute_transition_scores(self, seq, scores, beam_indices, normalize_logits):
            return torch.full((seq.shape[0], 2), -0.1)

    class FakeProc:
        tokenizer = type("Tok", (), {"pad_token_id": 0})()

        def __call__(self, images, return_tensors):
            seen_batches.append(list(images))
            return type("Px", (), {"pixel_values": torch.zeros((len(images), 3, 4, 4))})()

        def batch_decode(self, seq, skip_special_tokens):
            out = []
            for _ in range(seq.shape[0]):
                out.append(f"line-{counter[0]}")
                counter[0] += 1
            return out

    reader = object.__new__(HandwritingReader)
    reader.model = FakeModel()
    reader.processor = FakeProc()
    reader.num_beams = 1
    return reader, seen_batches, generate_kwargs


def test_handwriting_read_prep_false_normalizes_modes_preserves_order_and_empty():
    """F-11: prep=False normalizes RGBA, palette transparency, La, 16-bit, and arrays via to_rgb."""
    reader, seen_batches, generate_kwargs = _stub_handwriting_reader()

    # Empty batch [] returns [] without invoking processor or model
    assert reader.read([], prep=False) == []
    assert reader.read([], prep=True) == []
    assert seen_batches == [] and generate_kwargs == []

    # 1. RGBA with transparent background (0,0,0,0) and dark stroke
    rgba = np.zeros((24, 60, 4), dtype=np.uint8)
    rgba[8:16, 10:50] = [15, 20, 25, 255]
    im_rgba = Image.fromarray(rgba, "RGBA")

    # 2. Palette mode 'P' with transparent index 0
    im_p = Image.new("P", (60, 24), 0)
    im_p.putpalette([0, 0, 0, 25, 25, 25] + [0] * 762)
    im_p.info["transparency"] = 0
    p_data = np.zeros((24, 60), dtype=np.uint8)
    p_data[8:16, 10:50] = 1
    im_p.putdata(p_data.ravel().tolist())

    # 3. Premultiplied 'La' mode
    la_raw = np.zeros((24, 60, 2), dtype=np.uint8)
    la_raw[8:16, 10:50] = [30, 255]
    im_la = Image.frombytes("La", (60, 24), la_raw.tobytes())

    # 4. 2-D grayscale ndarray and 4-channel RGBA ndarray
    arr_2d = np.full((24, 60), 210, dtype=np.uint8)
    arr_rgba = rgba.copy()

    inputs = [im_rgba, im_p, im_la, arr_2d, arr_rgba]
    res = reader.read(inputs, batch_size=2, prep=False)
    assert [t for t, _ in res] == ["line-0", "line-1", "line-2", "line-3", "line-4"]
    assert [len(b) for b in seen_batches] == [2, 2, 1]
    assert all(kw.get("use_cache") is True for kw in generate_kwargs)

    flat_ims = [im for b in seen_batches for im in b]
    assert all(im.mode == "RGB" and im.size == (60, 24) for im in flat_ims)
    # Transparent backgrounds became white (255, 255, 255); opaque strokes kept their dark colour
    assert flat_ims[0].getpixel((0, 0)) == (255, 255, 255) and flat_ims[0].getpixel((20, 12)) == (15, 20, 25)
    assert flat_ims[1].getpixel((0, 0)) == (255, 255, 255) and flat_ims[1].getpixel((20, 12)) == (25, 25, 25)
    assert flat_ims[2].getpixel((0, 0)) == (255, 255, 255) and flat_ims[2].getpixel((20, 12)) == (30, 30, 30)
    assert flat_ims[3].getpixel((0, 0)) == (210, 210, 210)
    assert flat_ims[4].getpixel((0, 0)) == (255, 255, 255) and flat_ims[4].getpixel((20, 12)) == (15, 20, 25)

    # prep=True also normalizes RGBA/palette transparency onto white before prep_line
    seen_batches.clear()
    res_prep = reader.read([im_rgba, im_p, arr_rgba], prep=True)
    assert len(res_prep) == 3
    for im in seen_batches[0]:
        assert im.mode == "RGB"
        assert im.getpixel((0, 0)) == (255, 255, 255)
        assert im.getpixel((20, 12))[0] < 100


def test_handwriting_read_prep_false_bundled_model_smoke():
    """F-11 & A-10 smoke test with the real bundled TrOCR checkpoint when present."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from ocr_scanner import handwriting as H

    if not os.path.exists(os.path.join(H.HW_DIR, "config.json")):
        pytest.skip("bundled handwriting checkpoint missing")

    sample_path = os.path.join(os.path.dirname(H.__file__), "samples", "handwriting_note.png")
    note = np.asarray(Image.open(sample_path).convert("RGB"))
    crop = note[: note.shape[0] // 2, :]
    ink = crop.mean(axis=2) < 200
    rgba = np.zeros((crop.shape[0], crop.shape[1], 4), dtype=np.uint8)
    rgba[ink] = [25, 25, 25, 255]
    im_rgba = Image.fromarray(rgba, "RGBA")
    im_rgb_white = convert.to_rgb(im_rgba)

    reader = H.HandwritingReader(local_only=True)
    assert reader.read([], prep=False) == []
    r_rgba, r_rgb = reader.read([im_rgba, im_rgb_white], prep=False)
    assert r_rgba == r_rgb
    assert len(r_rgba[0]) > 0 and 0.0 < r_rgba[1] <= 1.0


# ---------------------------------------------------------------- B-16: Static immutable FEATURE_NAMES

def test_feature_names_is_static_immutable_and_matches_bundled_models():
    assert isinstance(features.FEATURE_NAMES, tuple)
    assert len(features.FEATURE_NAMES) == 39
    with pytest.raises(AttributeError):
        features.FEATURE_NAMES.append("extra")  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        features.FEATURE_NAMES[0] = "mutated"  # type: ignore[index]

    names = features.feature_names()
    assert isinstance(names, list) and names == list(features.FEATURE_NAMES)

    for path in (infer.REAL_MODEL_PATH, infer.SYNTHETIC_MODEL_PATH):
        if os.path.exists(path):
            bundle = joblib.load(path)
            assert list(bundle["feature_names"]) == list(features.FEATURE_NAMES)

    # Concurrent compute() across 8 threads returns deterministic (gh*gw, 39) matrices
    im = Image.new("RGB", (64, 48), (180, 175, 160))
    ref_X, ref_shape = features.compute(im)
    assert ref_X.shape[1] == 39
    barrier = threading.Barrier(8)
    outputs = [None] * 8

    def worker(idx: int):
        barrier.wait()
        outputs[idx] = features.compute(im)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for X, shape in outputs:
        assert shape == ref_shape and np.array_equal(X, ref_X)


# ---------------------------------------------------------------- A-14: Thread-safe upload decompression-bomb check

@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_concurrent_uploads_enforce_max_image_pixels_without_global_warning_filter_race(monkeypatch):
    """Two overlapping uploads must never bypass Image.MAX_IMAGE_PIXELS or leak global warnings.filters."""
    pytest.importorskip("flask")
    from flask import Flask
    from ocr_scanner import api

    app = Flask(__name__)
    app.register_blueprint(api.ocr_bp)

    buf_small = io.BytesIO()
    Image.new("RGB", (40, 40), "white").save(buf_small, "PNG")  # 1600 px <= 3000
    small_png = buf_small.getvalue()

    buf_over = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(buf_over, "PNG")  # 4800 px > 3000 (between 1x and 2x limit)
    over_png = buf_over.getvalue()

    e_a_decoding = threading.Event()
    e_b_opened = threading.Event()
    e_a_done_upload = threading.Event()

    real_exif = api.ImageOps.exif_transpose
    real_open = api.Image.open

    def hooked_exif(im):
        if threading.current_thread().name == "Upload-A":
            e_a_decoding.set()
            e_b_opened.wait(timeout=5)
        return real_exif(im)

    def hooked_open(fp, *a, **kw):
        if threading.current_thread().name == "Upload-B":
            e_b_opened.set()
            e_a_done_upload.wait(timeout=5)
        return real_open(fp, *a, **kw)

    class FakePipe:
        def run(self, image):
            e_a_done_upload.set()
            return {
                "text": "ok",
                "lines": [],
                "words": [],
                "page": {"width": image.size[0], "height": image.size[1]},
                "seconds": 0.0,
                "models": {"detector": "fake", "recogniser": "fake"},
                "preprocessing": {},
            }

    monkeypatch.setattr(api, "_pipeline", FakePipe())
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 3000)
    monkeypatch.setattr(api.ImageOps, "exif_transpose", hooked_exif)
    monkeypatch.setattr(api.Image, "open", hooked_open)

    filters_before = list(warnings.filters)
    results = {}

    def do_post(key: str, payload: bytes):
        with app.test_client() as c:
            resp = c.post(
                "/api/ocr",
                data={"image": (io.BytesIO(payload), "page.png")},
                content_type="multipart/form-data",
            )
            results[key] = (resp.status_code, resp.get_json())

    ta = threading.Thread(target=do_post, args=("A", small_png), name="Upload-A")
    tb = threading.Thread(target=do_post, args=("B", over_png), name="Upload-B")
    ta.start()
    assert e_a_decoding.wait(timeout=5)
    tb.start()
    ta.join(timeout=5)
    tb.join(timeout=5)

    assert results["A"][0] == 200
    assert results["B"] == (400, {"error": "image has too many pixels"})
    assert list(warnings.filters) == filters_before


# ---------------------------------------------------------------- F-14: ocr_scanner.page logger with root at ERROR

def test_page_detection_failure_logs_to_ocr_scanner_page_when_root_is_error(monkeypatch, caplog):
    if infer.load_model() is None:
        pytest.skip("no scanner model file")

    def broken(*a, **k):
        raise RuntimeError("synthetic quad failure")

    monkeypatch.setattr(infer, "detect", broken)
    root_logger = logging.getLogger()
    prev_level = root_logger.level
    root_logger.setLevel(logging.ERROR)
    try:
        with caplog.at_level("WARNING", logger="ocr_scanner.page"):
            res = infer.scan(Image.new("RGB", (120, 90), "white"), "gray")
    finally:
        root_logger.setLevel(prev_level)

    assert res["method"] == "fallback"
    assert any(
        r.name == "ocr_scanner.page" and "RuntimeError" in r.getMessage() and "synthetic quad failure" in r.getMessage()
        for r in caplog.records
    )
