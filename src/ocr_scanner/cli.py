"""Command line: `ocr-scanner IMAGE [options]` reads one photo or scan; `ocr-scanner serve` starts the HTTP API.

    ocr-scanner page.jpg                          # the text, one line per text line, to stdout
    ocr-scanner page.jpg --json result.json       # also the full result (lines, words, boxes, flags)
    ocr-scanner page.jpg --no-handwriting --no-scanner --deskew
    ocr-scanner serve --port 8000                 # POST /api/ocr, GET /api/ocr/status (needs [server])

The v2 pipeline (ocr_scanner.Scanner) is used when the [handwriting] extra (transformers) is installed,
else the printed-only v1 pipeline (ocr_scanner.OcrPipeline); --v1 forces v1. Everything runs on the
CPU from the bundled weights; nothing is downloaded. Lines that need a person to check their numbers
are marked on stderr (and with "confirm_numbers" in the JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _jsonable(o):
    """json.dump fallback for numpy scalars and arrays in a result."""
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serialisable")


def read_image(path: str):
    """The image with its EXIF orientation applied, fully loaded."""
    from PIL import Image, ImageOps
    with Image.open(path) as f:
        image = ImageOps.exif_transpose(f)
        image.load()
    return image


def build_reader(*, handwriting: bool = True, page_scanner: bool = True, deskew: bool = False,
                 weights: str = "finetuned", force_v1: bool = False, model_root: str | None = None):
    """(reader, "v2" | "v1", note). v2 when transformers is installed (or handwriting is off), else v1."""
    from ocr_scanner import has_handwriting
    note = ""
    v2 = not force_v1 and (has_handwriting() or not handwriting)
    if v2:
        from ocr_scanner.scanner import Scanner
        return (Scanner(handwriting=handwriting, page_scanner=page_scanner, deskew=deskew, weights=weights,
                        model_root=model_root), "v2", note)
    if not force_v1:
        note = ("transformers is not installed (pip install 'ocr-scanner[handwriting]'): reading printed text "
                "only, without turning the page upright")
    if deskew:
        note = (note + "; " if note else "") + "--deskew needs the v2 pipeline and is ignored"
    from ocr_scanner.pipeline import OcrPipeline
    return OcrPipeline.load(weights, use_scanner=page_scanner, model_root=model_root), "v1", note


def v1_line_flags(ln: dict) -> dict:
    """A v1 line with the flags v2 lines carry, decided as the HTTP API decides them for v1 (ocr_scanner.api._line):
    nobody checked the script, so any number or unit asks for confirmation."""
    from ocr_scanner import common
    from ocr_scanner.scanner import LOW_CONFIDENCE
    return {**ln, "script": "printed", "script_known": False,
            "low_confidence": bool(ln["confidence"] < LOW_CONFIDENCE),
            "confirm_numbers": common.line_confirm_numbers(ln, script_known=False,
                                                           flag_misread_digits=common.FLAG_MISREAD_DIGITS),
            "has_numbers": common.has_number_or_unit(ln["text"])}


def _check_output_path(path: str, flag_name: str) -> str | None:
    """Validate an output file path during preflight without creating or truncating existing files."""
    if os.path.isdir(path):
        return f"{flag_name} output path is a directory: {path}"
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        return f"{flag_name} parent directory does not exist: {parent}"
    if os.path.exists(path):
        if not os.access(path, os.W_OK):
            return f"{flag_name} output path is not writable: {path}"
    elif not os.access(parent, os.W_OK):
        return f"{flag_name} output directory is not writable: {parent}"
    return None


def _silence_progress_bars() -> None:
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
    except Exception:
        pass


def read_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ocr-scanner", description="Read the text in a photo or scan of a document.",
                                 epilog="`ocr-scanner serve --help` for the HTTP API.")
    ap.add_argument("image", help="photo or scan (JPEG, PNG, WebP, TIFF, ...)")
    ap.add_argument("--json", metavar="OUT", help="write the full result as JSON to this file ('-' for stdout)")
    ap.add_argument("--text", metavar="OUT", help="write the plain text to this file instead of stdout")
    ap.add_argument("--no-handwriting", action="store_true", help="printed reader only (no routing, no TrOCR)")
    ap.add_argument("--no-scanner", action="store_true", help="skip the page-scanner stage (for scans and screenshots)")
    ap.add_argument("--deskew", action="store_true", help="straighten slightly tilted text first (v2 only)")
    ap.add_argument("--weights", choices=["finetuned", "pretrained"], default="finetuned",
                    help="printed recogniser: fine-tuned (default) or docTR's pretrained one")
    ap.add_argument("--v1", action="store_true", help="use the printed-only v1 pipeline")
    ap.add_argument("--model-root", help="folder with the model files (default: the bundled ones, or $OCR_MODEL_ROOT)")
    ap.add_argument("--quiet", action="store_true", help="no notes on stderr")
    a = ap.parse_args(argv)
    if os.path.isdir(a.image):
        print(f"ocr-scanner: error: path is a directory, not an image file: {a.image}", file=sys.stderr)
        return 2
    if not os.path.isfile(a.image):
        print(f"ocr-scanner: error: no such file: {a.image}", file=sys.stderr)
        return 2
    if a.model_root is not None and not os.path.isdir(a.model_root):
        print(f"ocr-scanner: error: --model-root directory does not exist: {a.model_root}", file=sys.stderr)
        return 2
    if a.json and a.json != "-":
        err = _check_output_path(a.json, "--json")
        if err:
            print(f"ocr-scanner: error: {err}", file=sys.stderr)
            return 2
    if a.text:
        err = _check_output_path(a.text, "--text")
        if err:
            print(f"ocr-scanner: error: {err}", file=sys.stderr)
            return 2
    try:
        image = read_image(a.image)
    except Exception as e:  # unreadable, truncated, not an image
        print(f"ocr-scanner: error: cannot read {a.image} as an image: {e}", file=sys.stderr)
        return 2
    if a.quiet:
        _silence_progress_bars()
    try:
        reader, pipeline, note = build_reader(handwriting=not a.no_handwriting, page_scanner=not a.no_scanner,
                                              deskew=a.deskew, weights=a.weights, force_v1=a.v1,
                                              model_root=a.model_root)
    except Exception as e:
        print(f"ocr-scanner: error: cannot load models: {e}", file=sys.stderr)
        return 2
    if note and not a.quiet:
        print(f"ocr-scanner: note: {note}", file=sys.stderr)
    result = dict(reader.run(image))
    result.pop("page_image", None)
    result["pipeline"] = pipeline
    result["image"] = os.path.abspath(a.image)
    if pipeline == "v1":
        result["lines"] = [v1_line_flags(ln) for ln in result["lines"]]
        result["confidences"] = [ln["confidence"] for ln in result["lines"]]
        result.setdefault("preprocessing", {"quarter_turns": 0, "orientation_confidence": None,
                                            "deskew_degrees": 0.0, "flip_check": None})
    if a.json:
        if a.json == "-":
            json.dump(result, sys.stdout, indent=1, ensure_ascii=False, default=_jsonable)
            sys.stdout.write("\n")
        else:
            try:
                with open(a.json, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=1, ensure_ascii=False, default=_jsonable)
            except OSError as e:
                print(f"ocr-scanner: error: cannot write --json output {a.json}: {e}", file=sys.stderr)
                return 2
    text = result["text"]
    if a.text:
        try:
            with open(a.text, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError as e:
            print(f"ocr-scanner: error: cannot write --text output {a.text}: {e}", file=sys.stderr)
            return 2
    elif a.json != "-":
        print(text)
    if not a.quiet:
        flagged = [ln["text"] for ln in result["lines"] if ln.get("confirm_numbers")]
        if flagged:
            print(f"ocr-scanner: check these numbers against the page ({len(flagged)} line"
                  f"{'s' if len(flagged) != 1 else ''}):", file=sys.stderr)
            for t in flagged:
                print(f"  {t}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        from ocr_scanner.server import main as serve_main
        return serve_main(argv[1:])
    return read_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
