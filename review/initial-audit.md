# `OCR-Scanner` Code Review and AgentC Test Audit

Reviewed revision `ec7ca0d` (v0.1.0)

> [!IMPORTANT]
> **Headline Verdict:** The `ocr_scanner` codebase is thoughtfully engineered, well-documented, and passes **100% of its official test suite (`465 passed, 0 failed, 0 skipped` in `236.18s`)** when installed from a built wheel, with full SHA-256 weight integrity and zero runtime downloads on the default bundled path. However, combined static code review and `AgentC`'s 65+ adversarial/edge-case probes uncovered **15 concrete issues** (**4 High**, **7 Medium**, **4 Low**) across clinical dose-safety rules, missing-checkpoint network/HTTP fallbacks, float/int32 image conversion, HTTP API state/error handling, `sdist` packaging, and `v1`/`v2` contract parity.

---

## 1. Static Code Review of `OCR-Scanner`

### 1.1 Architectural Strengths
- **Zero-cost lazy import** ([__init__.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/__init__.py#L21-L37), [api.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/api.py#L46-L55)): `import ocr_scanner` and `GET /api/ocr/status` execute in `< 1 ms` without importing `torch`, `doctr`, or `transformers`.
- **Conservative multi-stage safety gates**:
  - **180° recovery** ([orientation.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/orientation.py#L127-L141), [scanner.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/scanner.py#L95-L104)): `flip_margin` compares recogniser confidence upright vs rotated 180° on up to 48 largest word crops and successfully rescues upside-down pages misclassified by `predict_k`.
  - **Safe page-scanner cropping** ([pipeline.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/pipeline.py#L69-L85), [pipeline.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/pipeline.py#L185-L200)): Perspective warp is accepted only when `confidence >= 0.60`, `area <= 0.90`, `>= 98%` of detected word centres lie inside the quad, `>= 98%` of word count is retained after warping, and mean recognition confidence improves by `>= 0.02`.
  - **TrOCR hallucination guard on rules/dashes** ([scanner.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/scanner.py#L203-L237)): `keep_printed` + `looks_like_rule` prevent TrOCR from turning horizontal rules or dashed dividers into invented English words.
- **Bounded single-worker HTTP concurrency** ([api.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/api.py#L103-L110), [server.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/server.py#L19-L60)): Running all PyTorch inference on a single `ThreadPoolExecutor(max_workers=1)` prevents per-thread PyTorch allocator bloat, bounded by `_slots = BoundedSemaphore(3)`, `Retry-After: 10`, decompression-bomb checks prior to pixel decode, and loopback Origin/Host guards.

### 1.2 Pipeline Map & Defect Hotspots

```mermaid
flowchart LR
    IN["Input Image / Upload<br/>(F-06 to_rgb8, F-09 421, F-15 state)"] --> OR["Orientation & Flip Check<br/>(F-04 HTTP download, F-14 1-line)"]
    OR --> PS["Page Scanner<br/>(F-08 sdist data, F-13 model_root)"]
    PS --> DET["docTR Detection + Printed Rec<br/>(F-07 1-byte ckpt, F-10 v1 empty lines)"]
    DET --> RT["Script Classifier + TrOCR<br/>(F-05 HF download, F-11 prep=False)"]
    RT --> NUM["Clinical Number & Unit Rules<br/>(F-01 SOOmy, F-02 50mcq, F-03 Greek mu)"]
    NUM --> OUT["JSON / CLI / API Output<br/>(F-12 coords & v1 CLI schema)"]
```

### 1.3 Code Review Issues Identified (Cross-Verified with `AgentC`)
1. **Clinical safety tokenization asymmetry (`F-01`, `F-02`, `F-03`)** in [common.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/common.py#L356-L416):
   - `_JOINED_DOSE` (line 365) splits `<num><unit>` only for `_UNIT_WORDS`, omitting `_MISREAD_UNITS` (`my`, `rng`, `mq`, `mI`, `rnl`, `rnL`, `rncg`, `mcq`, `rnmol`).
   - `has_misread_unit` (line 406) calls `_parts(text)` instead of `_misread_parts(text)` and never splits attached `<digits><misread_unit>` tokens (`50mcq`, `500my`).
   - `_UNIT_WORDS` / `_USUAL_SPELLING` / `_DOSE_UNITS` include `U+00B5` (`µg`) but omit Greek small letter mu `U+03BC` (`μg`), which `unicodedata.normalize("NFKC", "µg")` produces.
2. **Offline / no-cache violations on missing checkpoints (`F-04`, `F-05`)**:
   - [orientation.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/orientation.py#L32-L40): `pretrained=not have` triggers `doctr` URL download (with automatic fallback from `https://` to **plaintext `http://`**!) whenever `ckpt` is missing.
   - [handwriting.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/handwriting.py#L49-L67): `local_only: bool = False` and fallback to `HW_NAME = "microsoft/trocr-small-handwritten"` connect to `huggingface.co` whenever `config.json` is absent.
3. **Divergent deep-grey/float conversion (`F-06`)** in [convert.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/page/convert.py#L85-L111): `to_rgb` sanitizes `NaN`/`±Inf` first and shifts negative ranges, whereas `to_rgb8` computes `a.max()` before `nan_to_num` (without `posinf`/`neginf` bounds) and clips negative values to black.
4. **Shared pipeline state mutation & checkpoint validation in HTTP API (`F-07`, `F-15`)** in [api.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/api.py#L151-L168) and [api.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/api.py#L284-L299):
   - `missing_weights()` checks `weights_file_ok()` (`>= 1024 B`) only on `pretrained[stage]`, not `ckpt[stage]`, and `_v2_error` is latched permanently on non-v2 failures (e.g. corrupt `REC_CKPT`).
   - `_read_page_locked()` unconditionally resets `printed.use_scanner = False` and `pipe.do_deskew = False` in `finally:` instead of restoring their prior attribute values, mutating any `Scanner` instance shared outside `api.py` (and flipping `_load_v2()`'s initial `use_scanner=True` after the first request).
5. **Untrusted pickle deserialization & strict version pinning** in [models.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/models.py#L22), [orientation.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/orientation.py#L39), [scriptclf.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/scriptclf.py#L56), and [pyproject.toml](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/pyproject.toml#L19-L45):
   - `torch.load(..., map_location="cpu")` is called without `weights_only=True` (safe for SHA-256-verified bundled weights, but unsafe if `--model-root` points to untrusted `.pt` files; PyTorch 2.15 supports `weights_only=True` for state dicts).
   - Hard `==` pins in `pyproject.toml` (`pillow==12.3.0`, `numpy==2.5.4`, etc.) guarantee reproducibility in an isolated venv but force downgrades/conflicts when `ocr-scanner` is installed alongside newer packages (e.g., `pillow==13.0.0` pulled by `torchvision` CPU wheel).

---

## 2. `AgentC` Full Test Results

### 2.1 Official Test Suite & Packaging Summary
| Check | Target | Result | Details |
|---|---|---|---|
| Clean Venv & Pins | `/tmp/agentc-venv` (`Python 3.12.16`) | **PASS** | CPU `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu` + all `pyproject.toml` pins installed; `pip check` = `0` broken deps. |
| Wheel Audit | `ocr_scanner-0.1.0-py3-none-any.whl` | **PASS** | `207.22 MB`, 55 files: 19 `.py`, 26 weights + `MANIFEST.json` (100% SHA-256 match, all `< 100 MiB`), 4 samples. |
| Sdist Audit | `ocr_scanner-0.1.0.tar.gz` | **FAIL (`F-08`)** | [MANIFEST.in](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/MANIFEST.in#L4) omits `tests/data/*` and `tools/*`; running `pytest` from unpacked sdist fails **8 tests** with `FileNotFoundError`. |
| Official `pytest` | All 6 test files (installed wheel) | **PASS (`465 / 465`)** | **`465 passed, 0 failed, 0 skipped, 0 warnings`** in **`236.18s`** (`3m 56s`), including external installed-package CLI test. |
| Default Airgap Run | Dead proxy `127.0.0.1:9` + empty `$HOME` | **PASS** | `Scanner()`, `scan()`, `OcrPipeline` (`finetuned` & `pretrained`), CLI (`v1` & `v2`), and `/api/ocr` all pass with **0 files** written under `$HOME`. |

### 2.2 Performance, Memory & Real-Model Benchmarks (2x Xeon @ 2.30 GHz)
- **Import & Idle Server**: `import ocr_scanner` = `0.29 ms` (`+0.01 MB` RSS); `ocr-scanner serve` before first POST = `44.27 MB` RSS.
- **Cold Load & Peak Memory**:
  - `OcrPipeline.load()` (`v1`): **`7.10s`** load, `627.6 MB` post-load RSS, **`1,188.2 MB` (`1.16 GiB`)** peak `VmHWM`.
  - `Scanner()` (`v2`): **`9.49s`** load, `906.6 MB` post-load RSS, **`1,558.3 MB` (`1.52 GiB`)** peak `VmHWM`.
  - Live Waitress server (`6` concurrent requests): `3 x 200 OK` + `3 x 503 Retry-After: 10`; RSS grew by only **`+2.35 MB`** (`1,132.65 -> 1,135.00 MB`), confirming single-worker thread containment.
- **Bundled Sample & Rotation Highlights**:
  - **12/12 rotations (`0°/90°/180°/270°`)** across `printed_receipt.png`, `photo_page.jpg`, and `handwriting_note.png` returned exact upright text.
  - **Real `flip_check` rescue**: On `handwriting_note.png` rotated `270°`, `predict_k` misclassified `k=1` (`conf=0.7949`), leaving the page upside down (`180°`); `flip_check` (`margin=-0.3276 < -0.10`) detected the inversion, rotated `+2` turns to `quarter_turns=3`, and recovered the exact text.
  - **Beam search gain**: On `handwriting_note.png`, greedy `hw_beams=1` read `"melting notes for Tuesday"` (`conf=0.7934`), while `Scanner(hw_beams=2)` (`+0.31s`) read `"meeting notes for Tuesday"` (`conf=0.8277`).

---

## 3. Meta-Review of `AgentC`'s Final Test Campaign

We audited `AgentC`'s test scripts (phase1_inspect_packaging.py, phase4_offline_audit.py, phase5a_edge_cases.py, phase5b_http_server.py) and raw JSON outputs to verify its conclusions and evaluate test rigor:

1. **Verified Soundness**: Every one of `AgentC`'s 14 findings (`BUG-01`..`BUG-14`) was verified against source lines and raw execution outputs (`phase4_offline_audit.json`, `phase5a_edge_cases.json`, `phase5b_http_server.json`). Zero false positives. The workspace was left completely clean (`git status --ignored` empty) and the Waitress test daemon was cleanly terminated.
2. **State-Mutation Interaction Caught During Meta-Review (`F-15`)**:
   - In phase5a_edge_cases.py, `AgentC` assigned a single `scanner_v2 = ocr_scanner.Scanner()` instance to both `S._DEFAULT` and `api._pipeline` to conserve RAM. When section 3 (`exif_1_to_8`) called `POST /api/ocr` without `scanner=1`, [api.py](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/ec7ca0d/src/ocr_scanner/api.py#L296) executed `printed.use_scanner = False` in `finally:`, silently mutating `scanner_v2.ocr.use_scanner` from `True` to `False` for subsequent direct `scanner_v2.run(...)` calls in the same script!
   - Fortunately, `AgentC` ran section 2 (`rotated_photo_coordinate_space`) *before* section 3, so its page-scanner checks were unaffected — and this interaction empirically proves **Finding `F-15`**: `_read_page_locked` must save and restore prior `printed.use_scanner` / `pipe.do_deskew` state rather than clobbering them to `False`.
3. **Live HTTP Format Test Stimulus Nuance**:
   - In phase5b_http_server.py and phase5b_http_server.json, `AgentC` used a sparse `320x140` single-line `"TOTAL 12.50"` image for `PNG`/`JPEG`/`WEBP`/`MPO` uploads. All four returned `200 OK`, and that stimulus serendipitously exposed `F-14` (`predict_k` misrotating sparse single-line crops by `270°`, yielding `"6\n0\n-\n-\nT\n5\n-"`). Downstream tests should keep that `320x140` image as a dedicated orientation edge-case test while using a multi-line page (like `printed_receipt.png`) to assert text accuracy across `PNG`/`JPEG`/`WEBP`/`MPO` uploads.
4. **Scope Boundary**: Held-out accuracy benchmarks (`IAM`, `GNHK`, `FUNSD`, `SROIE`, `CORD`, `DocCornerDataset`) reside in `repo-trial` and are intentionally excluded from `OCR-Scanner`; any change to model weights, thresholds, or orientation heuristics (`F-14`) would require re-running `repo-trial` benchmarks, whereas all bug fixes in `F-01`..`F-13` and `F-15` are deterministic code/packaging/safety fixes testable directly inside `OCR-Scanner`.

---
