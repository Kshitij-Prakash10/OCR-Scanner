"""Tests for the page scanner (ocr_scanner.page): one stored synthetic photo, odd inputs, image modes."""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from ocr_scanner.page import geometry as geo
from ocr_scanner.page import infer

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@dataclass
class Sample:
    image: Image.Image
    corners: np.ndarray


@pytest.fixture(scope="module")
def sample() -> Sample:
    """A held-out synthetic test photo (seed 200004 of the original project's generator) and its page corners."""
    with open(os.path.join(DATA, "synthetic_photo_200004.json")) as f:
        meta = json.load(f)
    with Image.open(os.path.join(DATA, "synthetic_photo_200004.png")) as im:
        image = im.convert("RGB")
    return Sample(image, np.array(meta["corners"], float))


HAS_MODEL = os.path.exists(infer.MODEL_PATH)
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="bundled page-scanner model missing")




def test_corner_error_is_order_invariant():
    q = np.array([[0, 0], [10, 0], [10, 20], [0, 20]], float)
    assert geo.corner_error(np.roll(q, 1, 0), q) == pytest.approx(0)
    assert geo.corner_error(q + [1, 0], q) == pytest.approx(100 / np.hypot(10, 20))


@needs_model
def test_scan_finds_the_page(sample):
    res = infer.scan(sample.image, "gray")
    assert res["method"] == "ml" and res["page_found"]
    assert set(res) == {"page_found", "corners", "confidence", "image", "model_version", "method"}
    assert 0 <= res["confidence"] <= 1
    assert geo.corner_error(np.array(res["corners"]), sample.corners) < 3.0
    assert res["image"].mode == "L"
    w, h = res["image"].size
    assert 1.2 < max(w, h) / min(w, h) < 1.7


@needs_model
@pytest.mark.parametrize("mode,pil_mode", [("color", "RGB"), ("bw", "L")])
def test_scan_modes(sample, mode, pil_mode):
    res = infer.scan(sample.image, mode)
    assert res["image"].mode == pil_mode
    if mode == "bw":
        assert set(np.unique(np.asarray(res["image"]))) <= {0, 255}


def test_scan_rejects_bad_mode(sample):
    with pytest.raises(ValueError):
        infer.scan(sample.image, "sepia")


def test_fallback_without_model(monkeypatch, tmp_path, sample):
    monkeypatch.setattr(infer, "MODEL_PATH", str(tmp_path / "missing.joblib"))
    res = infer.scan(sample.image, "gray")
    W, H = sample.image.size
    assert res["method"] == "fallback" and res["page_found"] is False
    assert res["corners"] == [[0, 0], [W, 0], [W, H], [0, H]]
    assert res["image"].size == (W, H) and res["model_version"] == "none"


@pytest.mark.parametrize("img", [Image.new("RGB", (40, 30), (120, 120, 120)), Image.new("L", (3, 2), 255),
                                 Image.new("RGBA", (300, 200), (0, 0, 0, 0))])
def test_scan_never_raises_on_odd_images(img):
    res = infer.scan(img, "gray")
    assert res["method"] in ("ml", "fallback") and isinstance(res["image"], Image.Image)


# ---------------------------------------------------------------- no page: blank, noise, tiny

@needs_model
@pytest.mark.parametrize("img", [Image.new("RGB", (800, 600), "white"), Image.new("RGB", (1, 1), "white"),
                                 Image.new("RGB", (1, 1), "black"), Image.new("RGB", (31, 400), "white"),
                                 Image.new("RGB", (20, 20), (120, 120, 120))],
                         ids=["white-800x600", "white-1x1", "black-1x1", "31x400", "grey-20x20"])
def test_no_page_on_blank_or_tiny_images(img):
    res = infer.scan(img, "gray")
    assert res["page_found"] is False and res["method"] == "fallback"


@needs_model
@pytest.mark.parametrize("seed", [2026, 0, 1, 7, 12345])
def test_no_page_on_uniform_noise(seed):
    """Uniform random RGB noise used to give confidence ~0.63 and page_found=True."""
    img = Image.fromarray(np.random.default_rng(seed).integers(0, 256, (600, 800, 3), dtype=np.uint8))
    res = infer.scan(img, "gray")
    assert res["page_found"] is False and res["method"] == "fallback"


def test_tiny_image_is_rejected_before_the_quad_fit():
    prob = np.ones((8, 8))  # the classifier says "page" everywhere
    for size in ((1, 1), (31, 31), (31, 500)):
        res = infer.detect_from_prob(Image.new("RGB", size, "white"), prob, refine=False)
        assert res["page_found"] is False and res["confidence"] == 0.0


def test_noise_guard_keeps_a_real_page_and_rejects_noise(sample):
    """The guard needs inside == outside in colour AND texture AND no coherent step along the sides."""
    c = infer.coherence(sample.image, sample.corners)
    assert c["dprime"] > 0.2 and c["step_z"] > 5 and not infer.looks_like_noise(c)
    noise = Image.fromarray(np.random.default_rng(2026).integers(0, 256, (600, 800, 3), dtype=np.uint8))
    q = np.array([[200, 150], [600, 150], [600, 450], [200, 450]], float)
    c = infer.coherence(noise, q)
    assert c["dprime"] < infer.NOISE_MAX_DPRIME and infer.looks_like_noise(c)
    # a white page on the same noise: inside and outside differ, so it is kept
    a = np.asarray(noise).copy()
    a[150:450, 200:600] = 245
    assert not infer.looks_like_noise(infer.coherence(Image.fromarray(a), q))
    # a quad that fills the photo cannot be judged: never rejected
    full = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], float)
    assert not infer.looks_like_noise(infer.coherence(noise, full))


def _paper_gradient(seed=2026):
    """Plain paper-coloured photo with a lighting gradient and mild sensor noise (no page edge)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:600, 0:800].astype(np.float32)
    light = 0.75 + 0.25 * (xx + yy) / (800 + 600)
    im = np.array([245.0, 235, 210])[None, None] * light[..., None] + rng.normal(0, 2, (600, 800, 1))
    return np.clip(im, 0, 255).astype(np.uint8)


def test_blank_guard_rejects_a_plain_surface_and_keeps_real_edges(sample):
    q = np.array([[200, 150], [600, 150], [600, 450], [200, 450]], float)
    c = infer.coherence(Image.fromarray(_paper_gradient()), q)
    assert c["step"] < infer.BLANK_MAX_STEP and infer.looks_blank(c)  # the gradient alone is no edge
    a = _paper_gradient()
    a[:150], a[450:], a[:, :200], a[:, 600:] = 90, 90, 90, 90  # a blank page on a darker desk: kept
    assert not infer.looks_blank(infer.coherence(Image.fromarray(a), q))
    assert not infer.looks_blank(infer.coherence(sample.image, sample.corners))  # a real page with text
    full = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], float)
    assert not infer.looks_blank(infer.coherence(Image.fromarray(_paper_gradient()), full))  # cannot be judged


def test_blank_paper_photo_is_not_reported_as_a_page():
    """Even when the classifier is sure of a page, a quad on a plain surface is rejected."""
    prob = np.zeros((30, 40))
    prob[7:23, 10:30] = 1.0  # a classifier that is sure of a page in the middle
    res = infer.detect_from_prob(Image.fromarray(_paper_gradient()), prob, refine=False)
    assert res["page_found"] is False and "plain surface" in res.get("rejected", "")


# ---------------------------------------------------------------- image modes (scanner.convert)

def test_to_rgb_composites_transparency_on_white():
    from ocr_scanner.page.convert import to_rgb
    im = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    im.putpixel((1, 1), (10, 20, 30, 255))
    out = to_rgb(im)
    assert out.mode == "RGB" and out.getpixel((0, 0)) == (255, 255, 255) and out.getpixel((1, 1)) == (10, 20, 30)
    la = Image.new("LA", (2, 2), (0, 0))
    assert to_rgb(la).getpixel((0, 0)) == (255, 255, 255)
    p = Image.new("P", (2, 2), 0)
    p.info["transparency"] = 0
    assert to_rgb(p).getpixel((0, 0)) == (255, 255, 255)


def test_to_rgb_keeps_the_colour_of_partly_transparent_pixels():
    """A photo whose surroundings are partly see-through keeps their colour (compositing them on white
    hid the page edge: 20 synthetic test photos, IoU >= 0.9 fell from 0.75 to 0.40). Fully transparent
    pixels still become white. A layer with no opaque pixel at all follows the same rule (it used to be
    composited on white, so one opaque pixel anywhere changed every other pixel)."""
    from ocr_scanner.page.convert import to_rgb
    a = np.zeros((6, 6, 4), np.uint8)
    a[..., :3] = (40, 50, 60)  # a dark desk ...
    a[..., 3] = 128  # ... half see-through
    a[2:4, 2:4] = (240, 240, 230, 255)  # the opaque page
    a[0, 0] = (0, 0, 0, 0)  # a fully transparent pixel
    out = to_rgb(Image.fromarray(a, "RGBA"))
    assert out.getpixel((5, 5)) == (40, 50, 60) and out.getpixel((2, 2)) == (240, 240, 230)
    assert out.getpixel((0, 0)) == (255, 255, 255)
    la = np.zeros((4, 4, 2), np.uint8)
    la[..., 0], la[..., 1] = 30, 100
    la[1, 1] = (250, 255)
    assert to_rgb(Image.fromarray(la, "LA")).getpixel((3, 3)) == (30, 30, 30)
    assert to_rgb(Image.new("RGBA", (4, 4), (0, 0, 0, 128))).getpixel((0, 0)) == (0, 0, 0)  # no opaque pixel: the same rule


def _text_layer(peak=160, w=300, h=90):
    """Antialiased black text whose shape is in the alpha channel (peak alpha `peak`), nothing opaque."""
    from PIL import ImageDraw, ImageFilter
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rectangle((20, 30, 280, 60), fill=255)
    for x in range(30, 280, 25):
        ImageDraw.Draw(m).line((x, 20, x + 8, 70), fill=255, width=3)
    al = (np.asarray(m.filter(ImageFilter.GaussianBlur(1.2)), float) * peak / 255).astype(np.uint8)
    return np.dstack([np.zeros((h, w, 3), np.uint8), al])


@pytest.mark.parametrize("which", ["to_rgb", "to_rgb8"])
def test_one_distant_opaque_pixel_changes_nothing_else(which):
    """Two images that differ by one opaque pixel in a corner convert to (nearly) the same pixels, by
    direct input (scanner.convert.to_rgb) and on the upload path (scanner.api.to_rgb8). They used to differ
    by up to 160 grey levels: with no opaque pixel everything was composited on white."""
    from ocr_scanner.page.convert import to_rgb8
    from ocr_scanner.page.convert import to_rgb
    fn = to_rgb if which == "to_rgb" else to_rgb8
    photo = np.dstack([np.random.default_rng(2026).integers(0, 256, (60, 80, 3), dtype=np.uint8),
                       np.full((60, 80), 128, np.uint8)])  # a whole half see-through photo
    for a in (_text_layer(), photo):
        b = a.copy()
        b[-1, -1] = (255, 255, 255, 255)
        x = np.asarray(fn(Image.fromarray(a, "RGBA")), float)
        y = np.asarray(fn(Image.fromarray(b, "RGBA")), float)
        d = np.abs(x - y).max(-1)
        d[-1, -1] = 0  # the changed pixel itself
        assert d.max() <= 1 and d.mean() <= 0.01, (d.max(), d.mean())


def test_antialiased_text_keeps_its_contrast():
    from ocr_scanner.page.convert import to_rgb
    a = _text_layer()
    g = np.asarray(to_rgb(Image.fromarray(a, "RGBA")).convert("L"), float)
    al = a[..., 3]
    assert g[al == 0].min() == 255  # paper
    assert g[al >= 120].max() <= 5  # the text strokes are dark
    edge = (al > 0) & (al < 64)
    assert edge.any() and np.all(np.diff(g[edge][np.argsort(al[edge])]) <= 1)  # fainter is lighter, smoothly
    ramp = np.dstack([np.zeros((1, 256, 3), np.uint8), np.arange(256, dtype=np.uint8)[None]])
    out = np.asarray(to_rgb(Image.fromarray(ramp, "RGBA")))[0, :, 0].astype(int)
    assert out[0] == 255 and out[64] == 0 and np.all(np.abs(np.diff(out)) <= 4)  # no jump anywhere in alpha


def test_semi_transparent_overlay_keeps_its_content():
    """A whole page saved half see-through (alpha 128 everywhere): its own colours, so the text keeps
    its contrast (compositing on white halved it)."""
    from ocr_scanner.page.convert import to_rgb
    a = np.zeros((40, 60, 4), np.uint8)
    a[..., :3], a[..., 3] = 245, 128
    a[15:25, 10:50, :3] = 20
    out = np.asarray(to_rgb(Image.fromarray(a, "RGBA")).convert("L"))
    assert out[5, 5] == 245 and out[20, 30] == 20


def test_cut_out_and_16_bit_grey_are_unchanged():
    from ocr_scanner.page.convert import to_rgb8
    from ocr_scanner.page.convert import to_rgb
    cut = np.zeros((20, 30, 4), np.uint8)  # black under alpha 0, an opaque page in the middle
    cut[5:15, 5:25] = (230, 225, 220, 255)
    cut[8:10, 8:20, :3] = 15
    for fn in (to_rgb, to_rgb8):
        out = np.asarray(fn(Image.fromarray(cut, "RGBA")))
        assert (out[0, 0] == 255).all() and tuple(out[6, 6]) == (230, 225, 220) and tuple(out[9, 10]) == (15, 15, 15)
        im16 = Image.fromarray(np.tile(np.linspace(0, 65535, 256).astype(np.uint16), (4, 1)))
        g = np.asarray(fn(im16))[0, :, 0]
        assert g[0] == 0 and g[-1] == 255 and 126 <= g[128] <= 130


def test_direct_input_and_upload_convert_transparency_the_same():
    from ocr_scanner.page.convert import to_rgb8
    from ocr_scanner.page.convert import to_rgb
    rng = np.random.default_rng(2026)
    a = rng.integers(0, 256, (30, 40, 4), dtype=np.uint8)
    la = rng.integers(0, 256, (30, 40, 2), dtype=np.uint8)
    rgb_key = Image.new("RGB", (8, 8), (10, 20, 30))
    rgb_key.info["transparency"] = (10, 20, 30)
    p = Image.new("P", (8, 8), 0)
    p.putpalette([0, 0, 0, 50, 60, 70] + [0] * 762)
    p.info["transparency"] = 0
    for im in (Image.fromarray(a, "RGBA"), Image.fromarray(la, "LA"), rgb_key, p):
        assert np.array_equal(np.asarray(to_rgb(im)), np.asarray(to_rgb8(im))), im.mode
    assert to_rgb(rgb_key).getpixel((0, 0)) == (255, 255, 255)  # the transparent colour is paper


def test_to_rgb_scales_16_bit_and_keeps_negative_floats():
    from ocr_scanner.page.convert import to_rgb
    a16 = np.tile(np.linspace(0, 65535, 256).astype(np.uint16), (4, 1))
    im16 = Image.fromarray(a16)
    assert im16.mode.startswith("I;16")
    out = np.asarray(to_rgb(im16))[0, :, 0]
    assert out[0] == 0 and out[-1] == 255 and 120 <= out[128] <= 135 and np.all(np.diff(out.astype(int)) >= 0)
    f = Image.fromarray(np.tile(np.linspace(-1, 1, 201).astype(np.float32), (4, 1)))
    assert f.mode == "F"
    out = np.asarray(to_rgb(f))[0, :, 0]
    assert out[0] == 0 and out[-1] == 255 and 126 <= out[100] <= 129  # -1 black, 0 mid grey, 1 white
    assert len(np.unique(out[:100])) > 50  # the negative half is not cut off at black
    f01 = Image.fromarray(np.full((2, 2), 0.5, np.float32))
    assert to_rgb(f01).getpixel((0, 0)) == (128, 128, 128)  # values up to 1.0 read as 0..1
    i8 = Image.fromarray(np.full((2, 2), 200, np.int32))
    assert i8.mode == "I" and to_rgb(i8).getpixel((0, 0)) == (200, 200, 200)
    rgb = Image.new("RGB", (2, 2), (1, 2, 3))
    assert to_rgb(rgb) is rgb and to_rgb(Image.new("L", (2, 2), 7)).getpixel((0, 0)) == (7, 7, 7)


@needs_model
def test_scan_keeps_transparent_and_16_bit_images_visible():
    rgba = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    for mode in ("color", "gray", "bw"):  # used to come out black
        assert np.asarray(infer.scan(rgba, mode)["image"]).min() == 255
    ramp = Image.fromarray(np.tile(np.linspace(0, 65535, 300).astype(np.uint16), (200, 1)))
    out = np.asarray(infer.scan(ramp, "gray")["image"])
    assert out.mean() > 100  # used to be all black (I;16 clamped by convert("RGB"))


def test_colour_enhance_leaves_a_blank_page_white():
    from ocr_scanner.page import enhance
    for mode in enhance.MODES:  # "color" used to turn a flat white image black
        assert np.asarray(enhance.enhance(Image.new("RGB", (60, 40), "white"), mode)).min() == 255


# ---------------------------------------------------------------- HTTP API



def test_a_failure_inside_detection_is_logged_not_swallowed(monkeypatch, caplog, sample):
    def broken(*a, **k):
        raise RuntimeError("bad quad")

    if infer.load_model() is None:
        pytest.skip("no scanner model file")
    monkeypatch.setattr(infer, "detect", broken)
    caplog.set_level("ERROR")  # the root logger at ERROR: the warning must come from the package's own logger
    with caplog.at_level("WARNING", logger="ocr_scanner.page"):
        res = infer.scan(sample.image, "gray")
    assert res["method"] == "fallback"
    hits = [r for r in caplog.records if "RuntimeError" in r.getMessage() and "bad quad" in r.getMessage()]
    assert hits and all(r.name == "ocr_scanner.page" and r.levelname == "WARNING" for r in hits)
    assert infer.log.name == "ocr_scanner.page"


# ---------------------------------------------------------------- to_rgb8: deep greys with odd values

def _grey8(im):
    from ocr_scanner.page.convert import to_rgb8
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no "invalid value" or overflow warnings either
        out = to_rgb8(im)
    assert out.mode == "RGB" and out.size == im.size
    a = np.asarray(out)
    assert (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all()
    return a[..., 0]


@pytest.mark.parametrize("mode, values, expected", [
    ("F", [0.0, 0.25, 0.5, 1.0], [0, 64, 128, 255]),  # float 0..1
    ("F", [0.0, 64.0, 128.0, 255.0], [0, 64, 128, 255]),  # float 0..255
    ("I", [0, 100, 200, 255], [0, 100, 200, 255]),  # 8-bit values in a 32-bit image
    ("I", [0, 16384, 32768, 65535], [0, 64, 128, 255]),  # 16-bit values in a 32-bit image
    ("I;16", [0, 16384, 32768, 65535], [0, 64, 128, 255]),
    ("F", [-1.0, -0.5, 0.0, 1.0], [0, 64, 128, 255]),  # negative: the lowest value becomes black
    ("I", [-100, 0, 100, 155], [0, 100, 200, 255]),
    ("F", [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),  # all zero
])
def test_to_rgb8_scales_deep_greys(mode, values, expected):
    if mode == "I;16":
        im = Image.fromarray(np.array([values], np.uint16))
    else:
        im = Image.fromarray(np.array([values], np.float32 if mode == "F" else np.int32), mode)
    assert im.mode == mode
    assert _grey8(im).ravel().tolist() == expected


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_to_rgb8_ignores_nan_and_infinities(bad):
    """A NaN or infinite pixel becomes 0 and no longer decides the scale: an +Inf maximum, or a NaN, made
    the whole image black before. The finite pixels keep their values and contrast."""
    a = np.array([[0.0, 0.25, 0.5, 1.0, bad]], np.float32)
    out = _grey8(Image.fromarray(a, "F")).ravel().tolist()
    assert out == [0, 64, 128, 255, 0]
    a = np.array([[0.0, 64.0, 128.0, 255.0, bad, bad]], np.float32)
    assert _grey8(Image.fromarray(a, "F")).ravel().tolist() == [0, 64, 128, 255, 0, 0]


def test_to_rgb8_keeps_contrast_of_a_negative_gradient_with_bad_pixels():
    a = np.linspace(-50.0, 50.0, 11, dtype=np.float32).reshape(1, 11)
    a[0, 5] = np.nan
    a = np.concatenate([a, np.array([[np.inf] * 11], np.float32)])
    out = _grey8(Image.fromarray(a, "F"))
    row = out[0].tolist()
    assert row[0] == 0 and row[-1] == 255 and row[5] == 128  # NaN -> 0 -> the middle of -50..50
    assert all(b > a for a, b in zip(row[:5], row[1:5])) and all(b > a for a, b in zip(row[6:-1], row[7:]))


def test_to_rgb8_of_an_empty_image():
    im = Image.fromarray(np.zeros((0, 3), np.float32), "F")
    from ocr_scanner.page.convert import to_rgb8
    out = to_rgb8(im)
    assert out.mode == "RGB" and out.size == im.size

