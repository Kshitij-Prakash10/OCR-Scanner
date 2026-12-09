"""Turn any PIL image into 8-bit RGB without losing its content. Needs only Pillow and numpy.

A plain `image.convert("RGB")` makes transparent areas black, clamps 16-bit grey (I;16) to white and
cuts float images off at 0 and 255. `to_rgb` is used by the page scanner (ocr_scanner.page.infer.scan) and by
the OCR pipeline (ocr_scanner.pipeline.to_rgb is this function).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")
_DEEP_MODES = ("I;16", "I;16B", "I;16L", "I;16N", "I", "F")


def _grey_to_rgb(a: np.ndarray) -> Image.Image:
    g = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    return Image.fromarray(g).convert("RGB")


# Alpha at and above which a pixel keeps its own colour (alpha_to_rgb). Below it the colour is blended towards
# white in proportion to the alpha, down to white at alpha 0.
ALPHA_FULL = 64


def has_alpha(image: Image.Image) -> bool:
    """Whether the image carries transparency: an alpha channel, or a transparent colour of an 8-bit image
    (palette, RGB, L, 1). A transparent value of 16-bit or deeper grey is ignored: it is scaled instead."""
    return image.mode in _ALPHA_MODES or ("transparency" in image.info and image.mode in ("P", "RGB", "L", "1"))


def _la_to_la(image: Image.Image) -> Image.Image:
    """Unpremultiply a mode-'La' image to 'LA' (Pillow cannot convert 'La' directly to 'RGBA')."""
    w, h = image.size
    if w <= 0 or h <= 0:
        return Image.new("LA", image.size)
    raw = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(h, w, 2)
    lum = raw[..., 0].astype(np.float64)
    alpha = raw[..., 1]
    unpre = np.zeros((h, w), dtype=np.uint8)
    pos = alpha > 0
    if pos.any():
        unpre[pos] = np.clip(np.rint(lum[pos] * 255.0 / alpha[pos].astype(np.float64)), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([unpre, alpha], axis=-1))


def alpha_to_rgb(image: Image.Image) -> Image.Image:
    """RGB copy of an image with transparency, decided pixel by pixel.

    out = white + (colour - white) * min(1, alpha / ALPHA_FULL). Fully transparent pixels become white:
    the colour stored under them means nothing (cut-out PNGs store black there). Pixels with alpha of at
    least ALPHA_FULL (a quarter) keep their own colour: compositing a photo's half see-through
    surroundings on white lightened them towards the page and hid its edge (20 synthetic test photos
    with alpha 128 outside the page: IoU >= 0.9 fell from 0.75 to 0.40; keeping the colour gives 0.75,
    docs/scanner.md of the original project). In between, the colour fades towards white, so nearly transparent pixels with
    meaningless dark colour do not turn black and the result changes little when alpha changes a little.

    Each pixel depends only on its own colour and alpha, so pixels elsewhere in the image never change
    it. (Until 2026-11 an image with no opaque pixel at all was composited on white instead, and adding
    one opaque pixel anywhere switched every half see-through pixel to its own colour.)"""
    if image.mode == "La":
        image = _la_to_la(image)
    a = np.asarray(image.convert("RGBA"))
    w = np.minimum(a[..., 3:].astype(np.float32) / ALPHA_FULL, 1.0)
    out = 255.0 + (a[..., :3].astype(np.float32) - 255.0) * w
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB")


def to_rgb(image: Image.Image) -> Image.Image:
    """RGB copy of any PIL image (the image itself when it is already RGB).

    Transparency (an alpha channel or a transparent colour, has_alpha) is handled by alpha_to_rgb, as in
    ocr_scanner.page.api.to_rgb8: transparent areas become white, pixels at least a quarter opaque keep their
    colour, fainter ones fade towards white. 16-bit grey is scaled from 0..65535 to 0..255. Float (F) and
    32-bit integer (I) grey are scaled by their largest value when that is above 1.0 (F) or 255 (I);
    when they hold negative values, the lowest value becomes black, so nothing is cut off at zero.
    """
    mode = image.mode
    if has_alpha(image):
        return alpha_to_rgb(image)
    if mode == "RGB":
        return image
    if mode in _DEEP_MODES or mode.startswith("I;16"):
        a = np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if a.size == 0:
            return Image.new("RGB", image.size)
        if mode.startswith("I;16"):
            return _grey_to_rgb(a / 65535.0 * 255.0)
        lo = min(0.0, float(a.min()))  # negative values: shift, so the lowest value becomes black
        hi = float(a.max()) - lo
        if mode == "I" and lo == 0.0 and hi <= 255:
            scale = 255.0  # 8-bit values stored in a 32-bit image
        else:
            scale = max(hi, 1.0)
        return _grey_to_rgb((a - lo) / scale * 255.0)
    return image.convert("RGB")


__all__ = ["to_rgb", "to_rgb8", "alpha_to_rgb", "has_alpha", "ALPHA_FULL"]


def to_rgb8(im: Image.Image) -> Image.Image:
    """8-bit RGB copy of any PIL image, keeping what a person would see.

    A plain convert("RGB") drops the alpha channel, so a transparent page turns black and dark text
    on it disappears; and it clamps 16-bit grey values instead of scaling them, so the page turns one
    flat colour. Here transparency is handled exactly as in ocr_scanner.page.convert.to_rgb (has_alpha, then
    alpha_to_rgb: transparent areas become white paper, pixels at least a quarter opaque keep their
    colour, fainter ones fade towards white), and deep greys are scaled to 0..255. Only the scaling of
    32-bit integer and float grey differs from to_rgb (judged by 8-bit / 16-bit / 0..1 ranges here).
    """
    mode = im.mode
    if has_alpha(im):
        return alpha_to_rgb(im)
    if mode == "RGB":
        return im
    if mode.startswith("I;16") or mode in ("I", "F"):
        a = np.nan_to_num(np.asarray(im, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if not a.size:
            return Image.new("RGB", im.size)
        lo = float(a.min())
        top = float(a.max())
        if lo < 0:
            return _grey_to_rgb((a - lo) / max(top - lo, 1.0) * 255.0)
        if top <= 0.0:
            full = 1.0
        elif mode.startswith("I;16"):
            full = 65535.0
        elif mode == "I":  # 32-bit integers: 8-bit, 16-bit or wider values, judged by the largest one
            full = 255.0 if top <= 255 else 65535.0 if top <= 65535 else top
        else:  # float: 0..1 or 0..255 by convention, anything else by its own maximum
            full = 1.0 if top <= 1.0 else 255.0 if top <= 255 else top
        grey = np.clip(a / full * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return Image.fromarray(grey).convert("RGB")
    return im.convert("RGB")
