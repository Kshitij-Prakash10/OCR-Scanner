# OCR-Scanner

`ocr_scanner` reads the text in a photo or scan of a document. It handles printed text and handwriting,
turns pages that are upside down or on their side, and finds the page in a photo. It gives every line
and word a box and a confidence, and it flags lines whose numbers a person must check. Everything runs
on the CPU from weights bundled in the package. Nothing is downloaded at run time. Scope: English.

It is the OCR model of [repo-trial](https://github.com/Kshitij-Prakash10/repo-trial) (the Health Diary
app), copied out at merge commit `c849d7e` so that it can be used without the app. Only the inference
code and the weights are here. Training, evaluation, the datasets and the web app stay in repo-trial.
The code is unchanged except for the package layout and the model loading (see "Differences from
repo-trial").

```
image -> orientation (0/90/180/270) -> 180-degree check -> [deskew, off by default] -> page scanner
      -> text detection -> printed / handwritten routing per line -> printed or handwriting recogniser
```

## Install

Python 3.12 or newer (aligned with the pinned dependency wheels in `pyproject.toml`). The repository is about 240 MB, almost all of it model weights; the installed
package is the same size.

```bash
git clone https://github.com/Kshitij-Prakash10/OCR-Scanner
pip install "./OCR-Scanner[handwriting]"            # add ,server for `ocr-scanner serve`
```

Extras:

| Extra | Adds | Needed for |
|---|---|---|
| (none) | torch, torchvision, python-doctr, opencv-python, numpy, pillow, scipy, scikit-learn, joblib | the printed-only pipeline (v1) and the page scanner |
| `handwriting` | transformers, tokenizers, sentencepiece, safetensors, huggingface_hub | the full pipeline (v2): handwriting, turned pages |
| `server` | flask, waitress | `ocr-scanner serve` |
| `test` | pytest | the tests |

The versions are pinned to the set that was tested together (`requirements*.txt` hold the same pins).

**Linux, CPU only:** on Linux, plain `pip install torch` brings the CUDA build, which adds about 4 GB of
GPU libraries that this package never uses. To avoid them, install the CPU build of PyTorch first:

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install "./OCR-Scanner[handwriting]"
```

This needs download.pytorch.org. If that host cannot be reached, the normal install still works on the
CPU, only larger.

## Command line

```bash
ocr-scanner page.jpg                          # the text, one line per text line, on stdout
ocr-scanner page.jpg --json result.json       # also the full result (below)
ocr-scanner page.jpg --json -                 # the full result on stdout instead of the text
ocr-scanner scan.png --no-scanner             # a scan or screenshot: skip the page-finding stage
ocr-scanner page.jpg --no-handwriting         # printed reader only (faster)
ocr-scanner page.jpg --deskew                 # straighten slightly tilted text first (see Limits)
ocr-scanner page.jpg --v1                     # the printed-only pipeline
python -m ocr_scanner page.jpg                # the same without the script on PATH
```

Lines whose numbers must be checked against the page are also listed on stderr (`--quiet` turns these
notes off and suppresses model-loading progress bars). Other options: `--text out.txt`, `--weights pretrained` (docTR's recogniser without
fine-tuning) and `--model-root DIR` (below). Without the `handwriting` extra, the command uses the v1
pipeline and says so on stderr. The exit code is 2 when the input is missing, is a directory, is not a readable image, or an output path / `--model-root` is invalid.

Try it on the bundled samples, which are synthetic: `ocr-scanner $(python -c "import ocr_scanner,
os; print(os.path.dirname(ocr_scanner.__file__))")/samples/handwriting_note.png`.

## Python

```python
from ocr_scanner import Scanner, scan

text, confidences = scan("page.jpg")        # one confidence (0..1) per output line; models load once

scanner = Scanner()                         # load the models once (about 10 s), then reuse
result = scanner.run(pil_image)             # any PIL image; apply EXIF rotation first if it has one
for line in result["lines"]:
    print(line["text"], line["confidence"], line["script"], line["confirm_numbers"])
```

Useful `Scanner(...)` options are `handwriting=False`, `page_scanner=False`, `deskew=True`,
`orientation=False` (recommended when feeding pre-cropped single text lines or sparse strips) and `model_root=...`. The printed-only pipeline is
`from ocr_scanner import OcrPipeline; OcrPipeline.load().run(pil_image)`. It needs no transformers but
cannot turn pages or read handwriting well. `import ocr_scanner` is cheap: torch loads when a model is
first used.

### The result (`Scanner.run`, and the CLI's `--json`)

- `text`: the page text, one line per text line, in reading order.
- `confidences`: one value per line (present on both v2 and v1 CLI JSON).
- `lines`: one entry per line:
  - `text`, and `box` as `[x0, y0, x1, y1]` in final `page` pixels (plus additive `source_quad` / `input_quad`).
  - `confidence`, from 0 to 1. For printed lines it is the mean word confidence; for handwritten lines,
    the geometric mean token probability.
  - `min_number_confidence`: minimum printed word confidence among digit-bearing words on printed lines (or null).
  - `low_confidence`: the confidence is below 0.5.
  - `script`: `printed` or `handwritten`; `script_known` distinguishes confirmed printed script (`true`) from unknown script when routing did not run (`false`).
  - `confirm_numbers`: **a person must check this line's numbers against the page, whatever its
    confidence.** `confirm_reasons` lists why (e.g. routed handwriting, unknown script, numeric disagreement between readers, lost quantity, low printed numeric word confidence, or misread digits/units such as `"Metformin SOOmy"` / `"50mcq"`).
  - `has_numbers`: the text holds a number or unit. This is a quieter note, also given to printed lines.
  - `handwritten_share`: the mean probability that the line's words are handwritten.
  - `words`: indices into the top-level `words` list.
  - For lines sent to the handwriting reader, also `handwriting_text`, `handwriting_confidence`, and `numbers_disagree`. When
    the handwritten reading was chosen, also `printed_text` and `printed_confidence`.
- `words`: one entry per word, with `text`, `confidence`, `detection_score`, `box`, `source_quad`, `input_quad`, and
  `line`. `line` is the index of the word's line in `lines`, or null when its line read as empty and was
  left out.
- `page`: the `width` and `height` of the final working page that was read, and `is_scanner_crop`.
- `source`: dimensions entering `OcrPipeline.run` before the working downscale (after any v2 orientation/deskew).
- `input`: dimensions of the EXIF-transposed input image entering `Scanner.run` / `OcrPipeline.run`.
- `preprocessing`: `quarter_turns`, `orientation_confidence`, `deskew_degrees` and `flip_check` (always present; `null` when skipped).
- `scanner`: whether the page-finding stage found a page and used its crop, and why (`used`, `reason`,
  `page_found`, `confidence`, `corners` in `source` pixels, `input_corners` in `input` pixels, and `passes`).
- `models` and `seconds`. The CLI adds `pipeline` (`v2` or `v1`) and `image`.

**Coordinates:**
- `lines[].box` and `words[].box` are in `page` pixels: the final working image read by OCR, which may have been downscaled to at most a 2400-pixel long side (`MAX_SIDE = 2400`) and, when `page.is_scanner_crop` is true, perspective-warped (up to 2000 px long side).
- `source` is sized before the 2400 px working downscale in `OcrPipeline.run`, after any v2 `quarter_turns` and `deskew_degrees`. `scanner.corners` and `words[].source_quad` map into this `source` frame.
- `input` is the EXIF-transposed input image frame; `words[].input_quad`, `lines[].input_quad`, and `scanner.input_corners` invert the full chain (`EXIF-transposed input -> upright -> deskew -> working resize -> perspective warp`).
- Checked example: a 4032x3024 photo turned by `quarter_turns=1` has `input: {width: 4032, height: 3024}`, `source: {width: 3024, height: 4032}`, and (without warp) `page: {width: 1800, height: 2400}` (`sx = 1800/3024`, `sy = 2400/4032`); a point `(x_p, y_p)` in `page` maps to `source` via `(x_p / sx, y_p / sy)` and back to `input` via `(y_s, 3024 - x_s)`.

## HTTP API (optional)

```bash
pip install "./OCR-Scanner[handwriting,server]"
ocr-scanner serve --port 8000                 # listens on 127.0.0.1 only, unless --host says otherwise
curl -F image=@page.jpg http://127.0.0.1:8000/api/ocr
```

- **`POST /api/ocr`** takes the multipart field `image`: a JPEG, MPO, PNG or WebP, at most 10 MiB (`MAX_BYTES`),
  up to 50 MP for JPEG/MPO (`MAX_PIXELS`) or 25 MP for PNG/WebP (`MAX_PIXELS_OTHER`), 16 to 12,000 px per side,
  and at most a 20:1 aspect ratio (`MAX_ASPECT`). It also takes `scanner=1` to run the page-finding stage (off by default here) and
  `deskew=1`. It answers with `text`, `lines`, `words`, `page`, `seconds`, `models`, `pipeline` and
  `preprocessing`.
- **`GET /api/ocr/status`** says whether text can be read and with which pipeline without importing `torch`, `doctr`, or `transformers`.
- **Errors** are JSON (`{"error": "..."}`): 400 for bad input, 403 for cross-site `Origin`, 413 when the file exceeds 10 MiB, 421 for disallowed `Host`, 503 when the server is busy
  (with `Retry-After`) or cannot read text. Note: Waitress enforces a 32 MiB `max_request_body_size` cap and may close/reject bodies above 32 MiB before Flask can generate a JSON 413 response.
- **Load, queue and memory:** one page is read at a time on a single worker thread (because PyTorch keeps a thread pool and memory per calling thread). Up to 3 active/waiting requests (`MAX_WAITING = 3`) are accepted and may wait up to 60 seconds (`LOCK_WAIT = 60.0`) for the model lock; additional concurrent requests or lock timeouts return HTTP 503 with `Retry-After`. With v2 the server takes about 1.0–1.5 GB of memory once loaded, up to about 2 GB while a page is read.

## Models

| Stage | Model | Size |
|---|---|---|
| detection | docTR `fast_base`, pretrained | 66 MB |
| printed recognition | docTR `crnn_mobilenet_v3_large`, fine-tuned on FUNSD + SROIE + CORD | 18 MB |
| orientation | docTR `mobilenet_v3_small_page_orientation`, fine-tuned | 6 MB |
| 180-degree check | no model: printed-recogniser confidence on word crops as-is vs turned | - |
| printed / handwritten routing | small CNN on word crops (0.1 M parameters) | 0.3 MB |
| handwriting | `microsoft/trocr-small-handwritten`, fine-tuned (stored fp16, run fp32) | 119 MB |
| page scanner | gradient-boosted page classifier and quad fit, fine-tuned on real photos | 1 MB |

The weights are in `src/ocr_scanner/weights/`, and `weights/MANIFEST.json` gives the size and SHA-256 of
each file. By default all models load strictly offline from local files; docTR's download cache and the Hugging Face cache are never
used. To use other weights, point `OCR_MODEL_ROOT` (read at import), `Scanner(model_root=...)`,
`OcrPipeline.load(model_root=...)` or `--model-root` at a folder with the same layout:
`models/ocr/`, `models/doctr/`, `models/scanner*.joblib` and `checkpoints/`.
**Security note:** any custom `model_root` must be trusted, because the page scanner loads `joblib` (pickle-based) files in addition to PyTorch `weights_only=True` checkpoints.

repo-trial's measured results, on held-out test splits:

| Measure | Result |
|---|---|
| Orientation accuracy (2,732 page turns) | 0.993 |
| IAM test line CER (2,915 lines) | 0.055 |
| GNHK handwritten test lines CER / WER | 0.128 / 0.370 |
| GNHK handwritten pages, end to end, CER / WER | 0.259 / 0.536 |
| Printed page CER (FUNSD, SROIE, CORD) | 0.099, 0.102, 0.118 |

Details are in repo-trial's `reports/final_report.md` and `RESULTS.md`.

## Limits

- **Not clinically validated — always verify numbers against the source page.** No real prescription cohort has been evaluated. Both handwritten and printed readers can misread digits (including high-confidence decimal drops or TrOCR `,000` insertions on unclear digits). Never take a dose, value, or unit from OCR output without comparing it with the original document.
- **Some checks were measured on synthetic data only.** The number and unit flags, and the misread-digit
  check, were measured on invented lines and small public benchmark subsets, not on real clinical documents.
- **Handwritten pages end to end are still weak** (GNHK page CER 0.26). The handwriting reader does well
  on clean line crops, but the text detector was trained on printed text, and lines are grouped from its
  word boxes.
- **Sparse single-line crops and orientation:** the page-orientation classifier was trained on full pages and can misclassify very sparse single-line crops (e.g. a 320x140 single-line strip). When processing pre-cropped single lines, pass `Scanner(orientation=False)`.
- **Deskew is off by default.** Slope-aware line grouping handles moderate residual row tilt without resampling pixels; enable `--deskew` only for pages known to be heavily tilted.
- **Orientation on handwriting** is 97.4 % (GNHK), below the overall 99.3 %.
- **The page scanner's crop is used only when it preserves row geometry and reads better than the whole photo.** On real photos its outline is not always exact (SmartDoc mean IoU 0.76).
- **Speed and CPU threads:** about 2 to 5 s per page on 4 idle CPU cores, plus about 10 s to load the models. On shared/oversubscribed hosts, set `OMP_NUM_THREADS` (e.g. `OMP_NUM_THREADS=2` or `1`) or `torch.set_num_threads(...)` to avoid thread contention; the package leaves thread defaults untouched so idle machines keep full throughput.
- **English only**, and row-first reading order by default: two-column prose pages are read across columns unless callers opt into `common.group_lines(..., columns=True)`.
- **Licences:** some training data is research-only (IAM, FUNSD, parts of DocCornerDataset), and the
  original project has no licence file. See [MODELS_AND_DATA.md](MODELS_AND_DATA.md) before any use
  beyond research and evaluation.

## Tests

```bash
pip install "./OCR-Scanner[handwriting,server,test]"
cd OCR-Scanner && python -m pytest
```

The tests cover:

- the reading-order and number rules, the v2 scanner (with stand-in models), the page scanner and the
  HTTP API;
- the bundled weights, against their manifest;
- end to end on the samples, including a run with an empty HOME and no network, which shows that nothing
  is downloaded or cached;
- the installed package used from another folder.

Tests that need an extra skip without it. Without `pip install`, they run against `src/`.

## Differences from repo-trial

- **Package layout:** `ocr/` became `ocr_scanner/`, `ocr/scan.py` became `ocr_scanner/scanner.py`, and
  the page scanner's inference modules (`scanner/infer.py`, `geometry.py`, `features.py`, `enhance.py`
  and `convert.py`) became `ocr_scanner/page/`.
- **Helpers moved out of training modules:**
  - `rect_crop` moved from `ocr/hwdata.py` to `ocr_scanner/crop.py`.
  - The scanner's inference part of `ocr/scriptclf.py` was kept; its training code was left out.
  - `poly_mask` moved from `scanner/synth.py` to `ocr_scanner/page/geometry.py`.
  - `to_rgb8` moved from `scanner/api.py` to `ocr_scanner/page/convert.py`.
  - The training metrics were dropped from `common.py`.
- **Model loading:** the docTR detector, and the pretrained recogniser, are built empty and filled from
  the bundled files instead of docTR's download cache. The weights are the same, and so are the results.
  On the four samples and two of repo-trial's synthetic photos, the text matches repo-trial's
  `ocr.scan.Scanner` exactly.
- **New:** the `ocr-scanner` command, `ocr-scanner serve` (a minimal server around the original HTTP
  API), and `tools/make_manifest.py`.
