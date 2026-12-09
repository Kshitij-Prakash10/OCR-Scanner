"""Build the text detector and recogniser (docTR, PyTorch) from the bundled weights.

Nothing is downloaded: the fine-tuned recogniser is in weights/models/ocr/, and docTR's own pretrained
weights (the detector, and the recogniser for weights="pretrained") are in weights/models/doctr/. Each
model is built empty (pretrained=False) and filled from its file, strictly (every weight must match).
"""
from __future__ import annotations

import os

import torch

from ocr_scanner import common
from ocr_scanner.common import DET_CKPT, MODEL_DIR, REC_CKPT  # noqa: F401  (models.DET_CKPT etc. are used elsewhere)

DET_ARCH = "fast_base"  # chosen on validation in the original project
REC_ARCH = "crnn_mobilenet_v3_large"
MIN_WEIGHTS_BYTES = 1024  # the real files are megabytes; anything smaller is a broken or cut-off copy


def weights_file_ok(path: str) -> bool:
    """A weights file that can be loaded: a regular file of at least MIN_WEIGHTS_BYTES."""
    try:
        return bool(path) and os.path.isfile(path) and os.path.getsize(path) >= MIN_WEIGHTS_BYTES
    except OSError:
        return False


def _load_checkpoint(model, ckpt: str):
    """Load a checkpoint ({"model": state_dict} or a plain state_dict); every weight must match (strict)."""
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state, strict=True)
    return model


def _pretrained_file(path: str) -> str:
    if not weights_file_ok(path):
        raise FileNotFoundError(f"docTR pretrained weights not found: {path} (see weights/MANIFEST.json)")
    return path


def load_det(arch: str = DET_ARCH, ckpt: str | None = None, pretrained: str | None = None):
    """Detection model. ckpt: a fine-tuned checkpoint; without one, docTR's pretrained weights from the
    bundled file (pretrained, default common.DET_PRETRAINED). A named but missing ckpt raises."""
    from doctr.models import detection
    if ckpt:
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(ckpt)
        path = ckpt
    else:
        path = _pretrained_file(pretrained or common.DET_PRETRAINED)
    model = getattr(detection, arch)(pretrained=False, pretrained_backbone=False)
    return _load_checkpoint(model, path)


def load_rec(arch: str = REC_ARCH, ckpt: str | None = None, pretrained: str | None = None):
    """Recognition model. ckpt: a fine-tuned checkpoint; without one, docTR's pretrained weights from the
    bundled file (pretrained, default common.REC_PRETRAINED). A named but missing ckpt raises."""
    from doctr.models import recognition
    if ckpt:
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(ckpt)
        path = ckpt
    else:
        path = _pretrained_file(pretrained or common.REC_PRETRAINED)
    model = getattr(recognition, arch)(pretrained=False, pretrained_backbone=False)
    return _load_checkpoint(model, path)


def det_predictor(model, batch_size: int = 2):
    """Page images (uint8 RGB arrays) -> relative word boxes; aspect ratio kept, as in training."""
    from doctr.models import detection_predictor
    return detection_predictor(arch=model.eval(), pretrained=False, batch_size=batch_size,
                               preserve_aspect_ratio=True, symmetric_pad=True)


def rec_predictor(model, batch_size: int = 128):
    """Word crops (uint8 RGB arrays) -> (text, confidence)."""
    from doctr.models import recognition_predictor
    return recognition_predictor(arch=model.eval(), pretrained=False, batch_size=batch_size)
