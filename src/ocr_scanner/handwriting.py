"""Handwriting recogniser: TrOCR (line images -> text with a confidence per line).

The model is microsoft/trocr-small-handwritten at a pinned revision, or a fine-tuned copy in
checkpoints/ when one exists (see HW_DIR). It reads one text line at a time.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image

from ocr_scanner.common import CKPT_DIR

HW_NAME = "microsoft/trocr-small-handwritten"
HW_REVISION = "b4648cfa171985a6745f37ddd637e98c0da958ac"  # Hugging Face commit of HW_NAME (main, as used here)
HW_DIR = os.path.join(CKPT_DIR, "handwriting_v1")
MAX_TOKENS = 96
NO_REPEAT = 4  # stops the decoder from looping on short or unclear lines


LINE_H = 96  # px; cleaned lines are stored and fed at up to this height


def prep_line(crop: np.ndarray) -> np.ndarray:
    """Make a line crop look like a scanned line: grey, paper flattened to white, ink darkened.

    Photographed handwriting (coloured ink, shadows) is far from what the model was pretrained on;
    this step alone cut its error on GNHK validation lines by about a third. Returns RGB uint8."""
    import cv2
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    if g.shape[0] > LINE_H:
        g = cv2.resize(g, (max(8, int(round(g.shape[1] * LINE_H / g.shape[0]))), LINE_H), interpolation=cv2.INTER_AREA)
    k = max(15, (g.shape[0] // 2) | 1)
    bg = cv2.morphologyEx(cv2.medianBlur(g, 5), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(np.float32)
    n = np.clip(g.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255)
    lo = float(np.percentile(n, 2))
    # With very sparse ink, the low percentile can already be white.
    # Skip stretching in that case so the paper and sparse marks remain visible.
    if lo < 255:
        n = np.clip((n - lo) / max(255 - lo, 1) * 255, 0, 255)
    return np.repeat(n.astype(np.uint8)[..., None], 3, 2)


class HandwritingReader:
    """Wraps processor + model. `read` takes RGB arrays or PIL images of single text lines."""

    def __init__(self, path_or_name: str | None = None, revision: str | None = None, local_only: bool = True,
                 num_beams: int = 1, model_root: str | None = None):
        """Load the processor and model, from local files only unless asked otherwise.

        Without path_or_name: the fine-tuned copy in model_root (ocr_scanner.common.model_files) or HW_DIR. Its
        folder must hold config.json, else FileNotFoundError is raised before anything is loaded; it is always
        read with local_files_only=True, whatever local_only says. With path_or_name (a folder or a Hugging Face
        model name, e.g. HW_NAME, which gets HW_REVISION unless revision says otherwise): local_only=True (the
        default) uses only files already on this computer; fetching a model from the Hub needs an explicit
        local_only=False. num_beams: beam width of the decoder for read() (1: greedy, the default), an
        experiment (the original project's README, "Handwriting decoding (experiment)")."""
        if path_or_name is None:
            hw_dir = HW_DIR
            if model_root:
                from ocr_scanner.common import model_files
                hw_dir = model_files(model_root)["handwriting"]
            if not os.path.isfile(os.path.join(hw_dir, "config.json")):
                raise FileNotFoundError(f"handwriting model not found: {hw_dir} has no config.json "
                                        "(see weights/MANIFEST.json, or pass path_or_name)")
            path_or_name, local_only = hw_dir, True
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        kw = {"local_files_only": bool(local_only)}
        if revision is None and path_or_name == HW_NAME:
            revision = HW_REVISION
        if revision and not os.path.isdir(path_or_name):
            kw["revision"] = revision
        self.processor = TrOCRProcessor.from_pretrained(path_or_name, use_fast=False, **kw)
        self.model = VisionEncoderDecoderModel.from_pretrained(path_or_name, dtype=torch.float32, **kw).eval()
        self.name = path_or_name
        self.num_beams = int(num_beams)

    @torch.no_grad()
    def read(self, lines: list, batch_size: int = 8, num_beams: int | None = None,
             prep: bool = True) -> list[tuple[str, float]]:
        """(text, confidence) per line. Confidence is the geometric mean of the token probabilities.

        num_beams: None uses the reader's own setting (1 unless set in the constructor).
        prep applies prep_line first (the model is fine-tuned on lines prepared that way). With prep=False each
        line goes to the processor as 8-bit RGB made by ocr_scanner.page.convert.to_rgb: grey arrays become
        RGB, and transparent areas (an alpha channel or a palette's transparent colour) become white."""
        if num_beams is None:
            num_beams = getattr(self, "num_beams", 1)
        out = []
        if prep:
            arrs = [x if isinstance(x, np.ndarray) else np.asarray(x.convert("RGB")) for x in lines]
            ims = [Image.fromarray(prep_line(a)) for a in arrs]
        else:
            from ocr_scanner.page.convert import to_rgb
            ims = [to_rgb(x if isinstance(x, Image.Image) else Image.fromarray(np.asarray(x))) for x in lines]
        for i in range(0, len(ims), batch_size):
            px = self.processor(images=ims[i:i + batch_size], return_tensors="pt").pixel_values
            gen = self.model.generate(px, max_new_tokens=MAX_TOKENS, num_beams=num_beams, output_scores=True,
                                      no_repeat_ngram_size=NO_REPEAT,
                                      return_dict_in_generate=True)
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            scores = self.model.compute_transition_scores(gen.sequences, gen.scores,
                                                          getattr(gen, "beam_indices", None), normalize_logits=True)
            pad = self.processor.tokenizer.pad_token_id
            mask = gen.sequences[:, -scores.shape[1]:] != pad
            for t, s, m in zip(texts, scores, mask):
                s = s[m & torch.isfinite(s)]
                out.append((" ".join(t.split()), float(torch.exp(s.mean())) if len(s) else 0.0))
        return out
