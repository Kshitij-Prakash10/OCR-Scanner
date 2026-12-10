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
NO_REPEAT = 8  # wide enough for repeated doses ("2.5 mg / 2.5 mg / 2.5 mg") while curbing long loops


LINE_H = 96  # px; cleaned lines are stored and fed at up to this height


def _make_tail_loop_criteria():
    """Per-sequence stopping criterion: mark any row stuck in a 4x contiguous 1..4-token tail loop as done."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _TailLoopStop(StoppingCriteria):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
            batch_size, seq_len = input_ids.shape
            done = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
            if seq_len < 4:
                return done
            for r_idx, row in enumerate(input_ids):
                for k in (1, 2, 3, 4):
                    if seq_len >= 4 * k:
                        tail = row[-4 * k:]
                        chunk = tail[-k:]
                        if all(torch.equal(tail[m * k:(m + 1) * k], chunk) for m in range(3)):
                            done[r_idx] = True
                            break
            return done

    return StoppingCriteriaList([_TailLoopStop()])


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
        """num_beams: beam width of the decoder for read() (1: greedy, the default). An experiment, see
        the original project's README, "Handwriting decoding (experiment)". model_root: look for the fine-tuned copy there
        (ocr_scanner.common.model_files) instead of HW_DIR; ignored when path_or_name is given.
        When path_or_name is None, only the local fine-tuned checkpoint directory is used (never Hugging Face Hub)."""
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        if path_or_name is None:
            hw_dir = HW_DIR
            if model_root:
                from ocr_scanner.common import model_files
                hw_dir = model_files(model_root)["handwriting"]
            config_path = os.path.join(hw_dir, "config.json")
            if not os.path.isfile(config_path):
                raise FileNotFoundError(f"handwriting checkpoint not found: {config_path}")
            path_or_name = hw_dir
            effective_local_only = True
        else:
            effective_local_only = bool(local_only)
        kw: dict = {"local_files_only": effective_local_only}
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
             prep: bool = True, no_repeat_ngram_size: int | None = None,
             use_raw_logits: bool = True) -> list[tuple[str, float]]:
        """(text, confidence) per line. Confidence is the geometric mean of the token probabilities.

        num_beams: None uses the reader's own setting (1 unless set in the constructor).
        prep applies prep_line first (the model is fine-tuned on lines prepared that way)."""
        if not lines:
            return []
        if num_beams is None:
            num_beams = getattr(self, "num_beams", 1)
        from ocr_scanner.page.convert import to_rgb
        if no_repeat_ngram_size is None:
            no_repeat_ngram_size = NO_REPEAT
        stop_criteria = _make_tail_loop_criteria()
        out = []
        rgb = lambda x: to_rgb(Image.fromarray(x) if isinstance(x, np.ndarray) else x)
        ims = [Image.fromarray(prep_line(x if isinstance(x, np.ndarray) and x.dtype == np.uint8 and (x.ndim == 2 or x.shape[2:] == (3,)) else np.asarray(rgb(x))))
               if prep else rgb(x) for x in lines]
        for i in range(0, len(ims), batch_size):
            px = self.processor(images=ims[i:i + batch_size], return_tensors="pt").pixel_values
            gen = self.model.generate(px, max_new_tokens=MAX_TOKENS, num_beams=num_beams,
                                      output_scores=True, output_logits=True, use_cache=True,
                                      no_repeat_ngram_size=int(no_repeat_ngram_size),
                                      stopping_criteria=stop_criteria,
                                      return_dict_in_generate=True)
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            step_scores = (getattr(gen, "logits", None) or gen.scores) if use_raw_logits else gen.scores
            scores = self.model.compute_transition_scores(gen.sequences, step_scores,
                                                          getattr(gen, "beam_indices", None), normalize_logits=True)
            pad = self.processor.tokenizer.pad_token_id
            mask = gen.sequences[:, -scores.shape[1]:] != pad
            for t, s, m in zip(texts, scores, mask):
                s = s[m & torch.isfinite(s)]
                out.append((" ".join(t.split()), float(torch.exp(s.mean())) if len(s) else 0.0))
        return out
