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

Python 3.10 or newer. The repository is about 240 MB, almost all of it model weights; the installed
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

The versions are pinned to the set that was tested together (`requirements*.txt` hold the same pins;
`pip check` reports no conflicts). They are exact on purpose. Loosening them is a separate packaging
question, to be decided on an actual resolver failure or a tested compatibility matrix, not on guesswork.

**Linux, CPU only:** on Linux, plain `pip install torch` brings the CUDA build, which adds about 4 GB of
GPU libraries that this package never uses. To avoid them, install the CPU build of PyTorch first:

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install "./OCR-Scanner[handwriting]"
```

This needs download.pytorch.org. If that host cannot be reached (behind some proxies the first command
fails with "No matching distribution found"), skip it: the normal install takes the same versions from
PyPI and still runs on the CPU, only larger.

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
notes off). Other options: `--text out.txt`, `--weights pretrained` (docTR's recogniser without
fine-tuning) and `--model-root DIR` (below). Without the `handwriting` extra, the command uses the v1
pipeline and says so on stderr. The exit code is 2 when the file is missing or is not an image.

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
`orientation=False` and `model_root=...`. The printed-only pipeline is
`from ocr_scanner import OcrPipeline; OcrPipeline.load().run(pil_image)`. It needs no transformers but
cannot turn pages or read handwriting well. `import ocr_scanner` is cheap: torch loads when a model is
first used.

### The result (`Scanner.run`, and the CLI's `--json`)

- `text`: the page text, one line per text line, in reading order.
- `confidences`: one value per line.
- `lines`: one entry per line:
  - `text`, and `box` as `[x0, y0, x1, y1]` in pixels.
  - `confidence`, from 0 to 1. For printed lines it is the mean word confidence; for handwritten lines,
    the geometric mean token probability.
  - `low_confidence`: the confidence is below 0.5.
  - `script`: `printed` or `handwritten`.
  - `confirm_numbers`: **a person must check this line's numbers against the page, whatever its
    confidence.** It is set when the line went to the handwriting reader and one of its readings holds a
    number or dose unit. It is also set when a unit has no number of its own ("Omeprazole mg"), and when
    digits look misread as letters next to a unit, apart or joined ("Metformin SOO my", "Metformin
    SOOmy", "50 mcq", "50mcq", "11.8q/dL"). It never corrects the text or guesses the right dose; it
    only asks for a person to check. "μg" (Greek mu) counts as "µg", and "1−2" or "1—2" count as a
    range, as "1–2" does.
  - `has_numbers`: the text holds a number or unit. This is a quieter note, also given to printed lines.
  - `handwritten_share`: the mean probability that the line's words are handwritten.
  - `words`: indices into the top-level `words` list.
  - For lines sent to the handwriting reader, also `handwriting_text` and `handwriting_confidence`. When
    the handwritten reading was chosen, also `printed_text` and `printed_confidence`.
- `words`: one entry per word, with `text`, `confidence`, `detection_score`, `box`, `source_quad` and
  `line`. `line` is the index of the word's line in `lines`, or null when its line read as empty and was
  left out.
- `page`: the `width` and `height` of the page that was read, and `is_scanner_crop`.
- `preprocessing`: `quarter_turns`, `orientation_confidence`, `deskew_degrees` and `flip_check`.
- `scanner`: whether the page-finding stage found a page and used its crop, and why (`used`, `reason`,
  `page_found`, `confidence`, `corners` in input pixels).
- `source`: the `width` and `height` of the source frame (see Coordinates).
- `models` and `seconds`. The CLI adds `pipeline` (`v2` or `v1`) and `image`. With `--v1` (or without the
  handwriting extra) the CLI fills in the same keys as v2: `confidences`, and `preprocessing` with no turn
  and no deskew. A line that reads as empty is left out in both pipelines.

**Coordinates.** There are two frames:

- **The working page:** the frame of `page` and of every line and word `box`. It is the page that was
  read, after these steps:
  - the image was turned upright (`quarter_turns`; 1 or 3 swap width and height) and, with deskew,
    straightened (v2 only);
  - it was reduced so that its long side is at most 2400 px;
  - when `scanner.used` is true, it was cut out and perspective-warped to the found page.
- **The source frame:** the frame of `source`, `scanner.corners` and each word's `source_quad`. It is the
  image after the turn and deskew, but before the 2400 px reduction and the warp. With no turn and no
  deskew, that is the input image.

For example, a photo 3000 px long and turned on its side has `source` 3000 x 1260 (upright). Its `page`
is 2400 x 1008, and each `source_quad` is its `box` divided by 0.8 (tests/test_end_to_end.py checks this
and one known point). To draw boxes on the input image itself, undo `quarter_turns` (and any deskew) on
`source_quad`.

## HTTP API (optional)

```bash
pip install "./OCR-Scanner[handwriting,server]"
ocr-scanner serve --port 8000                 # listens on 127.0.0.1 only, unless --host says otherwise
curl -F image=@page.jpg http://127.0.0.1:8000/api/ocr
```

- **`POST /api/ocr`** takes the multipart field `image`: a JPEG, PNG or WebP, at most 10 MB, 16 to
  12,000 px a side. It also takes `scanner=1` to run the page-finding stage (off by default here) and
  `deskew=1`. It answers with `text`, `lines`, `words`, `page`, `seconds`, `models`, `pipeline` and
  `preprocessing`.
- **`GET /api/ocr/status`** says whether text can be read and with which pipeline.
- **Errors** are JSON: 400 for bad input, 413 when the file is too large, 421 for a request addressed
  to another host name while the server listens on 127.0.0.1 only, and 503 when the server is busy (with
  Retry-After) or cannot read text.
- **Status and fallback:** the status check never loads a model or imports torch. It counts a model file
  as present when it is a regular file of at least 1 kB. For the handwriting model it needs `config.json`
  and either one weights file or a shard index whose every shard is there. Loading uses the same rule,
  so the status and the loaded weights agree. If v2 fails to load and v1 loads, the server reads
  printed text only until restart. If both fail, it answers 503 and tries v2 again after 60 s.
- **Load and memory:** one page is read at a time. All model work runs on a single worker thread,
  because PyTorch keeps a thread pool and memory per calling thread. With v2 the server takes about
  1.5 GB of memory, up to about 2 GB while a page is read.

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
each file. The models load only from there; docTR's download cache and the Hugging Face cache are never
used. To use other weights, point `OCR_MODEL_ROOT` (read at import), `Scanner(model_root=...)`,
`OcrPipeline.load(model_root=...)` or `--model-root` at a folder with the same layout:
`models/ocr/`, `models/doctr/`, `models/scanner*.joblib` and `checkpoints/`. **Use only model folders you
trust.** The `.pt` checkpoints are read with `torch.load(weights_only=True)`, but the page scanner's
`.joblib` files are pickles and can run code when they are loaded. The handwriting model is read from
that folder with `local_files_only=True`. When a needed file is missing, loading raises
`FileNotFoundError`, and the command exits with code 2. Nothing is fetched from the internet instead.
`HandwritingReader(name, local_only=False)` is the one explicit way to fetch a model from the Hugging
Face Hub.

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

- **Handwritten numbers must be checked by a person.** The handwriting reader misreads doses with high
  confidence (2.5 mg read as 25 mg), so `confirm_numbers` is set whatever the confidence. Never take a
  dose, value or unit from this output without comparing it with the page.
- **Some checks were measured on synthetic data only.** The number and unit flags, and the misread-digit
  check, were measured on invented lines, not on real pages. The sample images are synthetic too. How
  they behave on real documents is not known.
- **Handwritten pages end to end are still weak** (GNHK page CER 0.26). The handwriting reader does well
  on clean line crops, but the text detector was trained on printed text, and lines are grouped from its
  word boxes.
- **Deskew is off by default.** It fixes synthetic skew but made real photos and scans worse at every
  angle in repo-trial's validation. Turn it on only for pages known to be tilted.
- **Orientation on handwriting** is 97.4 % (GNHK), below the overall 99.3 %. A page left on its side is
  not caught by the 180-degree check.
- **Sparse pages can be turned wrongly.** On small images that hold a single printed line, the
  orientation classifier sometimes turns the page by 90 degrees, and the line is then lost.
  - This was seen first by a reviewer of this package. On 40 such images (320 x 140 px, one line in
    four font sizes), 12 were turned this way, with classifier confidence 0.60 to 0.90.
  - Where you know the input is upright, use `Scanner(orientation=False)`; it read all 40 lines.
  - The threshold is not tuned on these images. A change to the model or the threshold needs its own
    held-out evaluation.
- **The page scanner's crop is used only when it reads better than the whole photo.** On real photos its
  outline is not always exact (SmartDoc mean IoU 0.76).
- **Speed:** about 2 to 5 s per page on 4 CPU cores, plus about 10 s to load the models. The first
  handwritten line is slower.
- **English only**, and no layout analysis: tables come out as lines in reading order.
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
- end to end on the samples, including runs with an empty HOME in which every network connection and
  name lookup is refused and recorded, which shows that nothing is downloaded or cached;
- the installed package used from another folder.

Tests that need an extra skip without it. Without `pip install`, they run against `src/`. The source
distribution includes the tests and their data, so `python -m pytest` also works in an unpacked sdist.
With an editable install (`pip install -e .`), the installed-package test skips, because the package
then resolves to the checkout.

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
