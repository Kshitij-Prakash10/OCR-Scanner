"""ocr_scanner: text from photos and scans of documents (printed and handwritten), on the CPU, offline.

    from ocr_scanner import Scanner, scan
    text, confidences = scan("page.jpg")          # one confidence (0..1) per text line
    result = Scanner().run(pil_image)             # every line and word with box, confidence and flags

Scanner (the "v2" pipeline) turns the page upright, finds the page in a photo, detects and reads the
text, and sends handwritten lines to a handwriting reader; it needs the [handwriting] extra
(transformers). OcrPipeline ("v1") reads printed text only and needs just the core packages. All
model weights are bundled in ocr_scanner/weights/; nothing is downloaded.

Importing this package is cheap: torch and the models load only when Scanner, scan or OcrPipeline is
first used.
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["Scanner", "scan", "OcrPipeline", "has_handwriting", "__version__"]


def has_handwriting() -> bool:
    """Whether the handwriting reader can run here (the transformers package is installed)."""
    import importlib.util
    try:
        return importlib.util.find_spec("transformers") is not None
    except (ImportError, ValueError):
        return False


def __getattr__(name: str):
    if name in ("Scanner", "scan"):
        from ocr_scanner.scanner import Scanner, scan
        return {"Scanner": Scanner, "scan": scan}[name]
    if name == "OcrPipeline":
        from ocr_scanner.pipeline import OcrPipeline
        return OcrPipeline
    raise AttributeError(f"module 'ocr_scanner' has no attribute {name!r}")
