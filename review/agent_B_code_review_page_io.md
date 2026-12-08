# Agent B: code review of the page scanner, I/O and packaging

Scope: `src/ocr_scanner/page/*`, `scanner.py`, `cli.py`, `server.py` (plus the HTTP input checks in
`api.py` that the server relies on), `pyproject.toml`, `requirements*.txt`, `MANIFEST.in`,
`tools/make_manifest.py`, `weights/MANIFEST.json` and `tests/`. Nothing under `src/` or `tests/` was
changed. All evidence scripts and their outputs are in
`/tmp/claude-0/s/258548303029/scratchpad/agentB/` (named `t_*.py` / `t_*.out` below). Environment:
`/home/user/venv`, Python 3.13.18, Pillow 12.3.0, torch 2.15.0, Flask 3.1.3.

## Summary

The page-scanner geometry holds up well. Corner ordering, the perspective warp (it matches an exact
crop pixel for pixel), degenerate quads, and 3,000 fuzzed probability maps all ran without one
exception. Odd image modes and tiny or extreme sizes also worked through the full v2 `Scanner`. The
weights match `MANIFEST.json`: all 26 files have the right SHA-256 and size, and none is missing or
unlisted. The `torch.load` calls are safe in practice, because torch 2.15 defaults to
`weights_only=True`. The CLI exit codes for missing files and non-images match the README.

The main problems are about contracts and packaging rather than crashes:

- **Coordinates:** for any input larger than 2400 px (every phone photo), boxes come back in the
  downscaled frame. The README says they match the input when nothing was turned. The scanner's
  `corners` are said to be "in input pixels", but they are in the frame after the page was turned.
- **Python version:** `requires-python >=3.10` cannot be installed with the pinned numpy and scipy,
  which need Python 3.12 or newer.
- **sdist:** the sdist leaves out `tests/data/` and `tools/`.

The rest are low-severity edge cases and documentation gaps.

## Findings

| ID | Severity | File:line | Title | Status |
|---|---|---|---|---|
| B-01 | high | pipeline.py:27,165-168,209; README.md:119-121; api.py:422-427 | Boxes are in a ≤2400 px downscaled frame; README says they match the input when no turn or deskew happened; the HTTP API gives no way to map them back | CONFIRMED |
| B-02 | medium | pyproject.toml:10,18-28; README.md:21 | `requires-python >=3.10` (README "3.10 or newer") but the pins need Python ≥3.12 | CONFIRMED |
| B-03 | medium | scanner.py:91; pipeline.py:184,210; README.md:116 | `scanner.corners` (and `source_quad`) are in the frame after the page was turned, not "input pixels" | CONFIRMED |
| B-04 | medium | MANIFEST.in:4 | sdist leaves out `tests/data/*` (and `tools/`), so the page-scanner tests error when run from the sdist | CONFIRMED |
| B-05 | low | page/convert.py:101-109 | `to_rgb8` turns a whole float image black when one pixel is NaN or ±inf | CONFIRMED |
| B-06 | low | page/convert.py:70-71,103-106 | 10/12-bit data in 16-bit (I;16) or 32-bit (I) containers comes out almost black (max 16/255) | CONFIRMED |
| B-07 | low | page/convert.py:79,111; page/infer.py:257 | Mode `La` raises in `to_rgb`/`to_rgb8`, and `infer.scan` raises even though its docstring says it never raises on a valid image | CONFIRMED |
| B-08 | low | page/geometry.py:341-347; page/infer.py:225-227 | `poly_mask` / `feats_poly` fill one extra row and column, against the documented "cell centre inside" rule (`_raster` gets it right) | CONFIRMED |
| B-09 | low | page/infer.py:110-114,264-272; pipeline.py:165-172 | Scale factors: `int()` truncation in the resize, then mapped back with one factor `s` for both axes; `_refine_image` uses the x scale for y | CONFIRMED (sub-pixel to a few px) |
| B-10 | low | page/infer.py:268 | When no page is found, `infer.scan` returns a downscaled image for large photos but a full-size one in its other fallbacks | CONFIRMED |
| B-11 | low | cli.py:93-114 | Output paths and `--model-root` are checked only after the full OCR run; failures end in a traceback with exit 1 | CONFIRMED |
| B-12 | low | cli.py:96-97 (handwriting load) | `--quiet` does not silence transformers' "Loading checkpoint shards" progress bar on stderr | CONFIRMED |
| B-13 | low | server.py:51-53; README.md:136 | The Host-mismatch answer (421) is `text/plain`; README says errors are JSON | CONFIRMED |
| B-14 | low | api.py:78-82,89,308-317; README.md:131-132 | The README limit "16 to 12,000 px a side" leaves out the 25 MP (PNG/WebP) and 50 MP (JPEG) caps and the aspect ≤20 rule; MPO is also accepted | CONFIRMED |
| B-15 | low | page/infer.py:65; models.py:22; orientation.py:39; scriptclf.py:56 | Pickle (joblib) model files from `OCR_MODEL_ROOT` / `--model-root` run code on load; manifest hashes are never checked; `torch.load` relies on an implicit default | CONFIRMED |
| B-16 | low | page/features.py:30,88-90 | `FEATURE_NAMES` is filled lazily with check-then-extend; a race could double it | SUSPECTED (not reproduced) |
| B-17 | low | tools/make_manifest.py:20,46-52; weights/MANIFEST.json | `scanner_real_metrics.json` gets the model's source label; the script has no check mode and lists stray files | CONFIRMED |
| B-18 | low | pyproject.toml:18-28; wheel | Wheel is 217 MB (over PyPI's default 100 MB per-file limit); transitive dependencies are not pinned despite "the set that was tested together" | CONFIRMED |

---

### B-01 (high): boxes are not in input pixels for inputs larger than 2400 px

**Description.** `OcrPipeline.run` shrinks every image whose long side is over `MAX_SIDE = 2400` before
detection (`pipeline.py:165-168`). `words[].box` and `lines[].box` are left in that downscaled frame. Only
`source_quad`, `first_pass_boxes` and `scanner.corners` are divided by `s`. README.md:119-121 says:
"boxes are in pixels of the page that was read: the input after it was turned upright and, with deskew,
straightened. They match the input image only when `quarter_turns` and `deskew_degrees` are 0." That
implies they do match when both are 0. For a typical 4032×3024 phone photo they are off by a factor of
0.595. The HTTP response (`api.py:422-431`) holds only `page` (the downscaled size). It has no `source`
size and no `source_quad`, so an API client has to infer the scale by comparing `page` with its own
upload. The `source` key in the CLI/Python result is not documented in README's result list.

**Why it is wrong.** Anyone who draws or crops boxes on the original photo gets them in the wrong place
on almost every real photo. This is also the case most likely to go untested (see Test-suite gaps).

**Evidence** (`cli/x1.json`, `cli/x4.json`): the bundled `printed_receipt.png`, read as is and at 4×
(3600×1680) with `--json -`:
```
x1 page {'width': 900, 'height': 420} source {'width': 900, 'height': 420} turns 0 deskew 0.0
   word0 box [61.5, 284.7, 196.9, 312.0]  source_quad [61.5, 284.7] [196.9, 312.0]
x4 page {'width': 2400, 'height': 1120} source {'width': 3600, 'height': 1680} turns 0 deskew 0.0
   word0 box [164.1, 759.2, 525.0, 831.9]  source_quad [246.1, 1138.8] [787.5, 1247.8]
```
A full v2 run on a blank 12000×600 image also returned `page` 120×2400 (`t_scanner_edge.out`).

**Suggested fix.** Either give `box` in input pixels (divide by `s`, as `source_quad` already is), or
document clearly that boxes are in the `page` frame, which can be downscaled. Document `source` and
return it, plus a scale factor or `source_quad`, from `/api/ocr`.

### B-02 (medium): the Python version support in the metadata and README is wrong

**Description.** `pyproject.toml:10` declares `requires-python = ">=3.10"` and README.md:21 says "Python
3.10 or newer". The pinned versions declare these minimums (read from the installed dist-info):
numpy 2.5.4 `>=3.12`, scipy 1.18.1 `>=3.12`, torch 2.15.0 `>=3.11`, python-doctr 1.1.0 `>=3.11`,
scikit-learn 1.9.1 `>=3.11`. torchvision 0.29.2 also excludes `3.14.1`.

**Why it is wrong.** `pip install` on Python 3.10 or 3.11 accepts the package and then fails to find
numpy, scipy or torch. Users get a resolver error instead of a clear "requires Python ≥3.12".

**Evidence.** The `grep Requires-Python */METADATA` output is reproduced in the description above. The
built wheel's METADATA says `Requires-Python: >=3.10` (`wheel_listing.out`, from the build in the
scratchpad).

**Suggested fix.** Set `requires-python = ">=3.12"` (and `!=3.14.1` if torchvision's exclusion matters).
Update the README, and add classifiers for the supported versions.

### B-03 (medium): `scanner.corners` and `source_quad` are not in input pixels when the page was turned

**Description.** `Scanner.run` turns the image upright (`scanner.py:86-87`) and passes the turned array
to `OcrPipeline.run` (`scanner.py:91`). Every "source" coordinate the pipeline makes (`scanner.corners`,
`source_quad`, `source` size) is therefore in the turned frame. README.md:116 says `corners` are "in
input pixels". The README coordinate note covers only `box`.

**Evidence** (`cli/turned.json`):
```
input size (420, 1000) turns 1 source {'width': 1000, 'height': 420}
scanner corners [[31.0, 46.6], [829.8, 23.1], [965.9, 365.4], [23.0, 365.7]]   # x up to 966 > input width 420
word0 source_quad [[225.6, 285.2], [428.7, 285.2], ...]
```

**Suggested fix.** Map the corners and `source_quad` back through the inverse quarter turn (and the
deskew rotation), or rename and document them as "upright-frame pixels".

### B-04 (medium): the sdist cannot run its own tests

**Description.** `MANIFEST.in:4` has `recursive-include tests *.py`, so `tests/data/synthetic_photo_200004.png`
and `.json` are left out. The `sample` fixture in `tests/test_page_scanner.py:25-32`, which 7 test functions (8 cases) use,
opens those files. `tools/make_manifest.py`, which the README lists as new and which `MANIFEST.json`'s
docs tell you to run, is not in the sdist either.

**Evidence.** I built the sdist from a clean `git ls-files` copy with setuptools 84.2.1.
`sdist_listing.out` has no `tests/data/` and no `tools/` entries. The wheel holds all 27 weight files
(26 plus `MANIFEST.json`) and the 4 samples (`wheel_listing.out`), so the wheel itself is fine.

**Suggested fix.** Add `recursive-include tests/data *` and `include tools/*.py`.

### B-05 (low): `to_rgb8` blacks out float images that hold NaN or inf

**Description.** `to_rgb8` (`page/convert.py:101-109`) computes `top = a.max()` on the raw array. With a
NaN, `top` is NaN, so `full` is NaN and every pixel is NaN, cast to 0. With +inf, `full` is inf and
everything becomes 0. `to_rgb` cleans the array with `nan_to_num` first and handles both cases.

**Evidence** (`t_convert.out`):
```
F with nan        to_rgb  ... min=0 max=255       to_rgb8 ... min=0 max=0   (RuntimeWarning: invalid value encountered in cast)
F with -inf/inf   to_rgb  ... min=0 max=128       to_rgb8 ... min=0 max=0
```
Impact is limited. The HTTP path (`api.py:293`) only accepts JPEG/PNG/WebP, which never decode to `F`.
Direct callers of `to_rgb8` are affected.

**Suggested fix.** Use `a = np.nan_to_num(a, nan=0, posinf=0, neginf=0)` before `top`, as `to_rgb`
does, or drop `to_rgb8` in favour of `to_rgb`.

### B-06 (low): high-bit-depth data that does not use the full 16-bit range comes out nearly black

**Description.** `I;16` is always scaled by 65535 (`convert.py:70-71`, `103-104`). A 16-bit grey PNG
holding 12-bit data (0..4095), which many scanners and medical/scientific tools write, ends up with
pixel values of 0..16. In mode `I`, `to_rgb8` scales 12-bit data by 65535 (max 16), while `to_rgb`
stretches it to 0..255. So the two converters disagree, and the upload path uses `to_rgb8`.

**Evidence** (`t_modes2.out`, `t_convert.out`):
```
16-bit grey PNG opens as I;16 ; 12-bit data:  to_rgb max 16  to_rgb8 max 16
I 0..4095      to_rgb max=255   to_rgb8 max=16
I constant 300 to_rgb 255       to_rgb8 1
```

**Suggested fix.** For 16-bit and 32-bit grey, stretch by the image's own range (or percentile) when
its maximum is well below the container's full scale. At minimum, make both converters agree and
document the behaviour.

### B-07 (low): mode `La` raises, against "never raises on a valid PIL image"

**Description.** `has_alpha` lists `"La"`, but `image.convert("RGBA")` from `La` is not supported in
Pillow 12.3. Both converters raise `ValueError`. `infer.scan` calls `to_rgb` outside its `try`
(`infer.py:257`), so it raises too, against the module docstring.

**Evidence** (`t_convert.out`, `t_la.out`): `infer.scan(La) RAISES ValueError conversion from La to L not supported`.

**Suggested fix.** Turn `La` into `LA` first (`image.convert("RGBa")`/`"RGBA"` is supported from `RGBa`;
for `La`, unpremultiply through numpy). Or move the conversion inside `scan`'s `try`.

### B-08 (low): polygon rasterisation is biased by a pixel

**Description.** The module's convention is "pixel i covers [i, i+1)" (`geometry.py` docstring).
`_raster` shifts by -0.5, so a cell counts when its centre is inside. `poly_mask` (`geometry.py:341-347`)
does not shift, and PIL's polygon fill includes the edges, so the mask gains one extra row and column on
the right and bottom. `feats_poly` (`infer.py:225-227`, docstring "cells whose centre is inside") uses
`poly_mask`. So do the confidence `pin`/`pout` (`infer.py:205-207`) and the `inside` mask of
`coherence` (`infer.py:159`).

**Evidence** (`t_polymask.out`): a quad [0,2]×[0,2] on a 4×4 grid gives 9 cells from `feats_poly` and 4
from `_raster`. `poly_mask(ss=4)` of [1,3]×[1,3] gives 0.25 coverage to pixel 3, which lies wholly
outside.

**Suggested fix.** Shift the vertices by -0.5 (×ss) as `_raster` does, then check that the thresholds
still hold. The effect on confidence is a fraction of a grid cell out of 128.

### B-09 (low): scale-factor handling

**Description.**
- `infer.scan` (`infer.py:264-272`) and `OcrPipeline.run` (`pipeline.py:165-172`) resize to
  `(int(W*s), int(H*s))`. The true per-axis scales are `int(W*s)/W` and `int(H*s)/H`, but coordinates are
  mapped back with `/ s`.
- Floating-point truncation makes the long side 2399 instead of 2400 for some sizes.
- `_refine_image` (`infer.py:110-114`) returns only the x scale and uses it for both axes, although the
  height is rounded separately.

**Evidence** (`t_scale.out`): 84 of 22,400 common photo sizes truncate the long side to 2399, for
example 4231×3173 → 2399×1799. The common sizes I checked (4032×3024, 4000×3000, 6000×4000) are exact.
The error is at most about one working pixel per axis (a few source pixels).

**Suggested fix.** Keep `sx, sy` and map back with them. Use `round()` instead of `int()` when resizing.

### B-10 (low): the size of the fallback image is inconsistent

**Description.** When a large photo has no page, `infer.scan` returns the enhanced *downscaled* `work`
image (`infer.py:268`). With no model, or after an exception, it returns the full-size image.
`test_fallback_without_model` checks only the full-size case.

**Evidence** (`t_infer.out`): `40000x40 ... out=(2400, 2)`, while the corners are still given at 40000×40.

**Suggested fix.** Always enhance and return the full-size `img`, or document that the output can be
downscaled.

### B-11 (low): CLI errors that come after the OCR run end in tracebacks

**Description.** `--json PATH` and `--text PATH` are opened only after `reader.run` (`cli.py:109,113`).
An unwritable path wastes the whole run and prints a Python traceback (exit 1). A `--model-root` without
the files also ends in a traceback. README.md:67 documents only exit 2 for a missing or non-image file,
and those cases do work.

**Evidence** (`cli/` runs):
```
--json /nonexistent/dir/r.json  -> exit=1, FileNotFoundError traceback (after reading)
--model-root /nonexistent       -> exit=1, FileNotFoundError: no fine-tuned checkpoint in /nonexistent/models/ocr
nope.png / . / empty.png / notimage.png / truncated.jpg -> exit=2 with a one-line message (correct)
```

**Suggested fix.** Check that output directories exist and that `--model-root` is valid before loading
models. Catch `OSError` and `FileNotFoundError` around loading and writing, and exit with 2 and a
one-line message. Report a directory argument as "not a file", not "no such file".

### B-12 (low): `--quiet` still writes to stderr

**Description.** transformers' "Loading checkpoint shards: 100%|…" progress bar is printed to stderr
under `--quiet`.

**Evidence.** The `receipt_exif6.jpg --quiet` run printed the bar. The CLI handled the EXIF rotation
correctly: `quarter_turns` 0, text read.

**Suggested fix.** Call `transformers.utils.logging.disable_progress_bar()` (or set
`HF_HUB_DISABLE_PROGRESS_BARS`) in `build_reader` when `--quiet` is given.

### B-13 (low): a non-JSON error from the server

**Description.** A request whose Host is not a loopback name gets `421 text/plain` (`server.py:51-53`).
README.md:136 says "Errors are JSON". The other errors are JSON: 403 for a foreign Origin, 404, 405,
413, 400 and 500.

**Evidence** (`t_server.out`): `Host evil.example (421, 'text/plain', ...)`.

**Suggested fix.** Return `jsonify({"error": ...}), 421`, or document the exception.

### B-14 (low): the README size limits for the HTTP API are incomplete

**Description.** `image_size_problem` (`api.py:308-317`) also rejects images over 25 MP (PNG/WebP), over
50 MP (JPEG/MPO) and with an aspect ratio over 20. README.md:131-132 says only "16 to 12,000 px a side".
MPO is accepted (`api.py:89`) but not documented.

**Evidence** (`t_server.out`): a 12000×12000 PNG and a 5000×5001 PNG got `400 "image has too many
pixels"`, and a 12000×600 PNG got 200.

**Suggested fix.** Document the pixel and aspect limits.

### B-15 (low): unsafe deserialization at the model-root trust boundary

**Description.** The page-scanner models are loaded with `joblib.load` (pickle, `infer.py:65`) from
`common.MODEL_ROOT`, which `$OCR_MODEL_ROOT` sets, or from `--model-root` / `model_root=` through
`pipeline.load_scanner_model`. A pickle in that folder runs arbitrary code. `MANIFEST.json` hashes are
checked only by a test, never at load time. The `torch.load` calls (`models.py:22`, `orientation.py:39`,
`scriptclf.py:56`) do not pass `weights_only`. They are safe only because torch ≥2.6 defaults to `True`,
and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` overrides that default (torch/serialization.py:1490-1501) for
callers that did not set the flag explicitly. Every bundled `.pt` loads with an explicit
`weights_only=True`.

**Evidence** (`t_joblib.out`, `t_weights_only.out`): a benign `__reduce__` payload written as a
`.joblib` printed "PAYLOAD EXECUTED during joblib.load" from `infer.load_model(path)`. All 5 `.pt` files:
`weights_only=True OK`.

**Suggested fix.** Pass `weights_only=True` explicitly. Check the bundled files' SHA-256 against
`MANIFEST.json` before `joblib.load`, or at least for the default root. Document that a model root must
be trusted. Optionally store the sklearn models in skops or ONNX.

### B-16 (low, SUSPECTED): first-use race on `FEATURE_NAMES`

**Description.** `features.compute` runs `if not FEATURE_NAMES: FEATURE_NAMES.extend(f)` on a
module-level list (`features.py:88-90`). Two threads making their first call at the same time could
both extend it. The list would then hold 78 names, and every later `compute` would build 78 columns.
`predict_prob` would then fail for the rest of the process. `pipeline.run` calls
`scanner_infer.detect` without the `try` that `infer.scan` has, so every OCR call would fail. `scan()`
has a lock only around building the `Scanner`, not around `run`.

**Evidence** (`t_featrace.out`): 200 trials with 4 threads and `setswitchinterval(1e-6)` did not hit
the race. It stays a hypothesis. The server is not affected: it uses one worker thread.

**Suggested fix.** Define `FEATURE_NAMES` statically, or fill it under a lock. Better, check
`model["feature_names"]` (present in both bundled models, 39 names, matching today) in `predict_prob`.

### B-17 (low): manifest tool details

**Description.** In `tools/make_manifest.py:20`, the prefix `"models/scanner_real"` matches
`models/scanner_real_metrics.json` before any metrics rule. The manifest therefore labels the metrics
file "page scanner fine-tuned on real photos (… scanner_real.joblib)". The script walks everything under
`weights/`, so `.DS_Store` or `__pycache__` files would be listed and hashed. It has no `--check` mode,
which would let CI compare the manifest with the files.

**Evidence.** `verify_manifest.out`: all 26 files OK, none missing or unlisted, total 235,242,990 bytes,
matching `total_bytes`. The label is visible in `MANIFEST.json`.

**Suggested fix.** Order the rules from most specific to least, skip hidden and cache files, and add a
`--check` option.

### B-18 (low): distribution size and reproducibility

**Description.** The wheel is 217,282,288 bytes and the sdist 217,318,554 bytes (`dist_sizes.out`).
PyPI's default per-file limit is 100 MB, so publishing would need a quota exception. The README installs
from a git clone, so this matters only for publishing. "Pinned to the set that was tested together"
covers direct dependencies only. python-doctr pulls in onnx, h5py, shapely, pypdfium2, rapidfuzz,
pyclipper, langdetect and others unpinned. torchvision 0.29.2 requires `torch>=2.14.0`, which is
consistent. `pip check` reports no broken requirements, and the pyproject and requirements pins are
identical.

**Suggested fix.** Provide a lock or constraints file (`pip freeze` of the tested environment). If
PyPI is a target, ship the weights separately.

---

## Things checked that are fine

- **Corner ordering:** `order_corners` returns TL, TR, BR, BL for shuffled input. `is_convex` rejects
  duplicate corners and bow-ties.
- **Warp:** `warp` reproduces an exact axis-aligned crop of 1-px stripes, so the half-pixel convention
  is correct (`t_warp_halfpixel.out`).
- **Fuzzing:** 3,000 random probability maps (polygons partly off-frame, 45° triangles, rectangles,
  noise; grids from 8 to 128 cells; refine on and off) ran through `detect_from_prob` and `warp` with no
  exception (`t_fuzz_fitquad.out`). `homography` raises `LinAlgError` on collinear corners, but `warp`
  is only reached for convex quads that cover at least 5 % of the image.
- **Full v2 `Scanner.run` on odd images:** all completed (`t_scanner_edge.out`). Cases: 1×1, 3×200,
  16×16, 16×320, 320×16 text, noise, 12000×600, and L, CMYK, P and 1-bit text images.
- **`infer.scan` on odd images:** handles tiny images, an aspect of 1000, RGBA, I;16 and images larger
  than `WORK_SIDE` (`t_infer.out`).
- **CLI:**
  - Missing file, directory, empty file, text file and truncated JPEG exit with 2 and a one-line
    message. No arguments gives an argparse usage error with exit 2.
  - EXIF orientation 6 is applied.
  - `--json -` writes only JSON to stdout.
- **Server:**
  - Bodies over 10 MB and over 11 MB get JSON 413.
  - A JSON body instead of multipart gets 400.
  - TIFF and BMP get 400, and a foreign Origin gets 403.
  - An exception in the pipeline gets JSON 500, and the per-request flags are reset.
  - Pillow's decompression-bomb limit is turned into a 400.
- **Server binding:** the default bind is 127.0.0.1. Loopback hosts get the Host allow-list, and the
  single worker thread and the busy 503 with Retry-After match the docs.
- **Packaging:** the scanner joblib files load without an `InconsistentVersionWarning` under
  scikit-learn 1.9.1. Their `feature_names` match `features.feature_names()`.

## Test-suite gaps

1. **No test of box coordinates on inputs larger than 2400 px** (B-01). All end-to-end and API images are
   at most 1,280 px. `test_end_to_end_on_a_generated_page` checks `page == {900, 420}` only.
2. **No test maps `scanner.corners` or `source_quad` back onto the input** for a turned page (B-03).
   `test_a_page_turned_by_90_degrees_is_turned_back` checks only the text.
3. **Weak tolerance in `test_scan_finds_the_page`** (`test_page_scanner.py:53`). A mean corner error
   below 3 % passes even though the current result misplaces the two top corners by 65 px and 59 px
   (`corner_error` 2.54 %, IoU 0.94, `t_corner_err.out`). The page's whole top edge is wrong. The same
   photo also gives different top corners at different input resolutions (top-left y = 120 at
   600/1111/3000 px, about 70 at 800/1600/2000/2400 px; `t_scale_consistency.out`). No test checks that
   detection does not depend on scale.
4. **No unit tests for the geometry module.** Missing: `order_corners`, `homography`, `warp`
   exactness, `output_size` (A4 snapping, the 2000 px cap, the 8 px floor), `refine_edges`, `fit_quad`
   on rotated or partly out-of-frame pages, `poly_mask` coverage (B-08). Only `corner_error` is tested.
5. **The server's security features are untested.** Nothing tests the Host allow-list (421), the
   Origin check (403), `create_app(allowed_hosts=…)`, `waitress_options()` or `server.main` argument
   handling (port range, missing flask). `grep Origin|421|allowed_hosts tests/` finds nothing.
6. **Accepted formats are not tested.** No test that WebP and MPO are accepted, that the 50 MP JPEG
   limit is separate from the 25 MP PNG limit, or that EXIF orientation is applied on upload or in the
   CLI. The CLI tests do not cover `--text`, `--json -` together with `--text`, unwritable output paths,
   `--model-root`, a directory argument, or `--quiet` silencing all stderr.
7. **Converter tests miss several modes.** Untested: NaN/inf floats in `to_rgb8` (B-05), 12-bit data in
   I;16 (B-06), `La`/`PA`/`CMYK`/`YCbCr`/`1`, and agreement between `to_rgb` and `to_rgb8` for `I`/`F`
   (they knowingly differ).
8. **`test_a_failure_inside_detection_is_logged_not_swallowed` uses a stale logger name**
   (`test_page_scanner.py:332`). `caplog.at_level(..., logger="healthdiary.scanner")` refers to the
   original project. The module logs to `"ocr_scanner.page"`, and the test passes only through
   propagation to the root logger.
9. **Leftovers of deleted tests.** There are empty blocks after `needs_model` (`test_page_scanner.py:37-40`),
   an empty "HTTP API" section (`:321-323`), and empty space in `test_scanner_v2.py` (around 120-125)
   and `test_pipeline.py` (87-92). Tests appear to have been removed without a replacement.
10. **The manifest test does not cover the tool.** `test_bundled_weights_match_the_manifest` checks the
    files, but nothing checks `tools/make_manifest.py` output (B-17), and the tests can't run from the
    sdist (B-04).
11. **No test fails on an unsupported Python version** (B-02); CI does not cover a version matrix.

## Hypotheses for testers

- **Phone photos:**
  - Upload a 4032×3024 JPEG (any phone photo) to `/api/ocr` or the CLI. Draw `box`es on the original:
    they will be shrunk toward the top-left by ×0.595.
  - Try the same with EXIF orientation 6 or 8 plus a 90° page. `scanner.corners` will lie outside the
    original image bounds.
- **Python versions:** `pip install ./OCR-Scanner` on Python 3.10 or 3.11 should fail in the resolver,
  not with a "requires Python" message.
- **sdist:** `python -m build --sdist`, unpack, `pip install .[test]`, then `pytest
  tests/test_page_scanner.py`. Expect FileNotFoundError in the `sample` fixture.
- **12-bit images:** a 16-bit grey PNG with 12-bit content (values 0..4095), such as a scanner or DICOM
  export, will come out near-black and read no text. Also try an `I`-mode TIFF with the Python API:
  `to_rgb` stretches it, `to_rgb8` does not.
- **Float TIFFs:** a float32 TIFF with a NaN pixel, passed through `api.to_rgb8` or any direct caller,
  gives an all-black page.
- **Page detection:**
  - Pages rotated about 45° in the photo: `order_corners` swaps width and height of the warped page
    past 45° (`t_geom.out`: +44° gives (424, 600), +46° gives (600, 424)). This should be harmless
    after the orientation stage, but check that the crop is then rejected rather than read sideways.
  - US Letter or 4:3 pages: `output_size` snaps any ratio within 15 % of √2 to A4, stretching Letter
    pages by about 9 %. Check recognition on narrow fonts.
  - A blank 12000×600 white image was turned by the orientation stage (`quarter_turns` 3) with no text
    present (`t_scanner_edge.out`). Feed blank or very wide strips and check `orientation_confidence`.
    This belongs to Agent A's orientation code.
- **Concurrent use:** call `ocr_scanner.scan()` from many threads at the very start of a process. That
  exercises B-16 and also `Scanner.run` re-entrancy, which is not documented as thread-safe.
- **Server warnings state:** `warnings.catch_warnings()` in `api._read_upload` changes process-global
  state from up to 3 concurrent request threads. Lower `Image.MAX_IMAGE_PIXELS`, send parallel uploads,
  and check whether the "error" filter for `DecompressionBombWarning` leaks or is lost. It is not
  exploitable with the current limits, because the API's own 25/50 MP caps are below Pillow's 89 MP
  warning threshold.
- **Decoding cost:** a progressive JPEG with very many scans within 10 MB and 50 MP, or a 50 MP CMYK
  JPEG, should be timed for decode cost while holding a slot.
- **Encoding:** run the CLI with `PYTHONIOENCODING=ascii` (or a cp1252 pipe on Windows) on a page with
  "µg", "°" or "€". `print(text)` and `json.dump(..., ensure_ascii=False)` may raise
  UnicodeEncodeError.
- **Model root without orientation weights:** `Scanner(model_root=...)` pointing at a folder without
  `checkpoints/orientation_v1/orientation.pt` makes `orientation.load_orient` build docTR with
  `pretrained=True`, which downloads. That breaks "nothing is downloaded" (orientation.py:37, Agent A's
  scope).
- **Headless servers:** on a slim Docker image without `libGL.so.1`, `opencv-python` (not `-headless`),
  which docTR requires, may fail at import.
