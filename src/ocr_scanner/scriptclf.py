"""Printed-vs-handwritten classifier for word crops (routes text to the right recogniser).

A small CNN on grey 32 x 96 word crops (about 0.1 M parameters). Inference only: the training code
stays in the original project (ocr/scriptclf.py there).
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from torch import nn

from ocr_scanner.common import CKPT_DIR

CKPT = os.path.join(CKPT_DIR, "scriptclf_v1", "scriptclf.pt")
H, W = 32, 96


def prep(crop: np.ndarray) -> np.ndarray:
    """Grey, height 32, aspect kept, right-padded (or squeezed) to width 96, contrast stretched. uint8."""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    h, w = g.shape
    nw = int(np.clip(round(w * H / max(h, 1)), 8, W))
    g = cv2.resize(g, (nw, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_LINEAR)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    if np.median(g) < 110:  # light text on dark: invert so ink is dark
        g = 255 - g
    out = np.full((H, W), int(np.median(np.concatenate([g[0], g[-1]]))), np.uint8)
    out[:, :nw] = g
    return out


class ScriptNet(nn.Module):
    """About 0.1 M parameters; output is one logit (positive = handwritten)."""

    def __init__(self) -> None:
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def to_tensor(crops: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0 - 0.5).unsqueeze(1)


def load_clf(ckpt: str = CKPT) -> ScriptNet:
    if not ckpt or not os.path.isfile(ckpt):
        raise FileNotFoundError(f"script classifier checkpoint not found: {ckpt}")
    model = ScriptNet()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state, strict=True)
    return model.eval()


@torch.no_grad()
def handwritten_prob(model: ScriptNet, crops: list[np.ndarray], bs: int = 256) -> np.ndarray:
    """P(handwritten) for RGB word crops."""
    if not crops:
        return np.zeros(0)
    x = [prep(c) for c in crops]
    return np.concatenate([torch.sigmoid(model(to_tensor(x[i:i + bs]))).numpy() for i in range(0, len(x), bs)])
