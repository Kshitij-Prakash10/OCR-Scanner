# Agent A – core pipeline code review

Scope: `src/ocr_scanner/api.py`, `pipeline.py`, `common.py`, `handwriting.py`, `orientation.py`,
`scriptclf.py`, `models.py`, `crop.py`, `__init__.py`, `__main__.py` (with `scanner.py` and
`page/convert.py` read only to follow the call flow). Repository at `ec7ca0d`. Environment: Python 3.13,
torch 2.15.0, python-doctr 1.1.0, transformers 4.57.1, OpenCV 5.0.0, Pillow 12.3.0, numpy 2.5.4.

All evidence scripts are in `/tmp/claude-0/s/258548303029/scratchpad/agentA/`. No file under `src/` or
`tests/` was changed. The machine was shared with other agents running models at the same time (load
average 12 to 14 on 4 cores), so absolute timings are inflated. Only the relative timings mean anything.

## Summary

The core code is careful overall. Image-mode handling (RGBA, LA, P, CMYK, I;16, I;16B, I, F, HSV, LAB),
deskew sign conventions, `rect_crop` orientation, homography direction, docTR padding removal and the
number-rule regexes (no ReDoS) all behaved correctly under test. The main problems are these:

1. **Reading order (`group_lines`) breaks on slightly tilted pages.** Deskew is off by default. At about
   3 degrees of tilt on a page 1000 px wide, words from neighbouring text lines merge into one output
   line, so a dose can end up on the wrong medicine. At 1.5 degrees every line is already split in two.
   A superscript or an opening quote that is detected as its own box is split off as a separate line
   that comes first.
2. **The coordinate frames in the result do not match the README.** Boxes are in the pixels of the
   working image, which is reduced to at most 2400 px. `scanner.corners`, `words[].source_quad` and
   `source` are in the pixels of the image after it was turned and deskewed. The README says "input
   pixels".
3. **Some dose-unit spellings are missed by the number rules.** Upper-case `IU`, all-caps `MG`/`ML`/`MCG`
   and the Greek mu `μg` do not count, so a handwritten "Heparin IU" or "METFORMIN MG" line gets no
   `confirm_numbers`.
4. **The handwriting decoder bans any 4-token n-gram from repeating**, so a line such as "10 mg 10 mg
   10 mg" cannot be read correctly.
5. **Missing checkpoints quietly fall back to downloading weights that were not fine-tuned** (orientation:
   docTR; handwriting: Hugging Face). This breaks the "nothing is downloaded" promise.
6. Smaller issues: v1 keeps empty lines and empty words, an absolute filesystem path is exposed in
   `models`, the KV cache is off during handwriting decoding, a zero-size image crashes, v1 lines are
   labelled `printed`, and `warnings.catch_warnings` is not thread-safe in the server.

## Findings

| ID | Severity | File:line | Title | Status |
|---|---|---|---|---|
| A-01 | high | common.py:58-98 | `group_lines` splits and interleaves lines on a slightly tilted page (deskew off by default) | CONFIRMED |
| A-02 | medium | common.py:78-93 | A small box that sorts first (superscript, opening quote) becomes its own line, placed before its line | CONFIRMED |
| A-03 | medium | pipeline.py:27,165-172,184,210,221-224 | Boxes and `page` are in the downscaled (≤2400 px) working frame, while `corners`, `source_quad` and `first_pass_boxes` are in input pixels; the README says boxes match the input | CONFIRMED |
| A-04 | medium | scanner.py:83-91,139; pipeline.py:184,210,224 | In v2, `scanner.corners`, `words[].source_quad` and `source` are in the pixels of the turned/deskewed image, not the input (README: "corners in input pixels") | CONFIRMED |
| A-05 | medium | common.py:130-137,203-220 | `IU`, `MG`, `ML`, `MCG` (capitals) and `μg` (U+03BC) are not dose units, so handwritten "Heparin IU" gets no `confirm_numbers` | CONFIRMED |
| A-06 | medium | handwriting.py:20,85-87 | `no_repeat_ngram_size=4` stops the decoder from producing repeated doses ("10 mg 10 mg 10 mg", "1 1 1 1 1") | CONFIRMED (tokenizer level) |
| A-07 | medium | orientation.py:128-136; handwriting.py:55-67 | A missing checkpoint quietly downloads weights that were not fine-tuned (docTR orientation, TrOCR base) | CONFIRMED (stubbed network) |
| A-08 | low | pipeline.py:203-217 | v1 keeps empty word readings: double spaces, empty lines kept, `line` never null, empty words pull the line confidence down | CONFIRMED |
| A-09 | low | scanner.py:140-141 → api.py:429 | `models.handwriting` holds the absolute checkpoint path, and the HTTP API returns it | CONFIRMED |
| A-10 | low | weights/checkpoints/handwriting_v1/generation_config.json; handwriting.py:85 | Handwriting decoding runs without the KV cache (`use_cache: false`) | CONFIRMED |
| A-11 | low | api.py:454 | v1 lines (script unknown) are reported as `"script": "printed"` | CONFIRMED |
| A-12 | low | pipeline.py:165; orientation.py:141-146 | A zero-size image raises ZeroDivisionError / cv2.error (Python API only) | CONFIRMED |
| A-13 | low | scanner.py:81-91 | Orientation, deskew and the 180-degree turn work on the full-resolution image before the 2400 px reduction (time and memory) | CONFIRMED (timing) |
| A-14 | low | api.py:396-397 | `warnings.catch_warnings()` changes process-global state while waitress runs 8 threads | SUSPECTED |
| A-15 | low | models.py:247; orientation.py:135; scriptclf.py:293; pipeline.py:88-100 | Safe checkpoint loading depends on torch's default `weights_only`; `model_root` scanner files are loaded with pickle | SUSPECTED (informational) |
| A-16 | low | scanner.py:95-97 | `preprocessing.flip_check` is missing when `orientation=False`; with v1 under the CLI, `preprocessing` is missing entirely | CONFIRMED (code path) |

---

### A-01 (high) `group_lines` splits and interleaves lines on a slightly tilted page

**Where:** `common.py:58-98` (used by `pipeline.py:173,212`).

**What:** A box joins a line only when its vertical centre lies between the line's median top and median
bottom. On a tilted page with deskew off (the default, see README "Limits"), the words drift down or up
along the line. Once the drift is larger than about half a text height, the line breaks into pieces.
The pieces are then sorted by their median centre, so the right half of line *n* comes after the left
half of line *n+1*. Once the drift is larger than the line pitch, words of two different text lines are
joined into one output line.

**Why it is wrong:** The README promises the text "in reading order". In this domain, merging the end of
one line (for example "5 mg") into the next line's medicine name is a safety problem.
`confirm_numbers` will not catch it, because the digits are real.

**Evidence** (`skew.py`, `order.py`): synthetic word boxes for an A4 page read about 1000 px wide, with
22 px text, a 36 px line pitch, 6 words per line and 12 lines:

```
   0 deg: output lines mixing words of different text lines = 0, output lines = 12 (true 12)
   1 deg: output lines mixing words of different text lines = 0, output lines = 12 (true 12)
 1.5 deg: output lines mixing words of different text lines = 0, output lines = 24 (true 12)
   2 deg: output lines mixing words of different text lines = 0, output lines = 24 (true 12)
   3 deg: output lines mixing words of different text lines = 11, output lines = 25 (true 12)
   5 deg: output lines mixing words of different text lines = 23, output lines = 28 (true 12)
```

`order.py` (3 degrees, 8 words a line, page about 2000 px wide):

```
L0w0 L0w1
L0w2 L0w3
L1w0 L1w1 L0w4 L0w5 L0w6        <- words of text line 1 and text line 0 on one output line
L1w2 L1w3 L0w7
```

**Suggested fix:** Group by local neighbourhood instead of a global horizontal band. Chain each word to its
nearest right-hand neighbour whose vertical overlap is at least 0.4 of the smaller height, and let the
line's extent follow the last word added, not the median of the whole line. A cheaper option is to
estimate the dominant baseline slope (a median of the slopes between neighbouring box centres, or
`O.estimate_skew`) and group on `y - x*tan(slope)`. Keep the reference test, and add tilted-page cases.

### A-02 (medium) A small box that sorts first starts its own line

**Where:** `common.py:78-93`.

**What:** Boxes are handled in order of their vertical centre. A small box whose centre is above the words
of its line (a superscript "2" in mg/m², a degree sign, an opening quote, an accent detected on its own)
is handled first. It starts a line whose extent is only that small box. The real words then fail the
`t <= cy <= b` test against that extent, so they start a second line. The small box is printed as a line
of its own, before its line.

**Evidence** (`order.py`):

```
boxes "Dose" "10" "mg/m" + superscript "2" (top 4 px above) + next line "Daily"
group_lines -> [[3], [0, 1, 2], [4]]
page_text   -> '2\nDose 10 mg/m\nDaily'
opening quote: [[0], [1, 2]]  -> '“\nTake two'
```

The existing test (`test_group_lines_keeps_a_small_word_on_its_line...`) covers only a small box that
sorts *after* the words (a comma). The bug is the case where it sorts first.

**Suggested fix:** Process boxes tallest first (or by height, descending) when seeding lines. Another option
is to let an existing line also take a box whose *own* vertical range contains the line's centre, and
then merge lines whose extents overlap by at least 0.4 of the smaller height.

### A-03 (medium) Boxes are in the downscaled frame; other coordinates are in input pixels

**Where:** `pipeline.py:27` (`MAX_SIDE = 2400`), `165-172`, `184`, `210`, `221-224`.

**What:** `OcrPipeline.run` reduces the photo so its longest side is at most 2400 px, then reports
`words[].box`, `lines[].box` and `page.width/height` in that reduced frame. `scanner.corners`,
`words[].source_quad` and `first_pass_boxes` are divided by `s`, so they are in the pixels of the image
that was passed in. The README ("Coordinates") says the boxes match the input image unless
`quarter_turns` or `deskew_degrees` is non-zero, and never mentions the reduction. A client that draws
boxes on a 12 MP phone photo will draw them in the wrong place. `source` (the original size, which
would let a client rescale) is not documented, and the HTTP API does not return it.

**Evidence** (`e2e.py`): the receipt sample scaled ×4 to 3600×1680, no turn and no deskew:

```
== receipt x4 (3600x1680), quarter_turns 0: page={'width': 2400, 'height': 1120, ...} source={'width': 3600, 'height': 1680}
   scanner corners: [[95.2, 179.3], [3017.7, 53.5], ...]          <- input pixels
   first line box (x4 run): [168.8, 170.9, 1467.2, 248.3]          <- working pixels
   expected in input px ~ [253.2, 256.4, 2197.2, 372.4]
```

**Suggested fix:** Either scale `box` values back by `1/s` (keeping `source_quad` as it is), or document
that boxes are in the `page` frame and add a `scale` field (with `source`) to the result and to the API
response. Use one frame for `corners`, `source_quad` and `box`, or label each one explicitly.

### A-04 (medium) In v2, "source"/"input" coordinates are those of the turned or deskewed image

**Where:** `scanner.py:83-91` (turn and deskew happen before `self.ocr.run`), `scanner.py:139`
(`"source": base["source"]`), `pipeline.py:184,210,224`.

**What:** `Scanner.run` turns (and optionally deskews) the array, then calls `OcrPipeline.run` on the
result. Everything that `OcrPipeline` calls "source" (`scanner.corners`, `words[].source_quad`,
`source.width/height`) is therefore in the pixels of the turned or deskewed image. The README says
`scanner.corners` is "in input pixels". With `quarter_turns` 1 or 3, the corners do not even fit inside
the input image.

**Evidence** (`e2e.py`): `turned_page.png` is 420×1000 (portrait):

```
== turned_page: page={'width': 1000, 'height': 420, ...} source={'width': 1000, 'height': 420} pre={'quarter_turns': 1, ...}
   scanner corners: [[31.0, 46.6], [829.8, 23.1], [965.9, 365.4], [23.0, 365.7]]   <- x = 965.9 > input width 420
```

`turns.py`: `photo_page.jpg` turned 0/90/180/270 degrees. All four were read correctly (quarter_turns
0/1/2/3), but `source` and `corners` are *identical* for all four inputs, including the 1050×1400 ones:

```
90  input (1050, 1400) pre 1 ... source {'width': 1400, 'height': 1050} | corners [[230.1, 160.3], [1209.2, 220.2]] ...
270 input (1050, 1400) pre 3 ... source {'width': 1400, 'height': 1050} | corners [[230.1, 160.3], [1209.2, 220.2]] ...
```

**Suggested fix:** In `Scanner.run`, map `corners` and `source_quad` back through the inverse quarter-turn
(and the inverse deskew affine) and set `source` to the true input size. Otherwise, rename the fields
and change the README.

### A-05 (medium) Usual spellings of dose units are not recognised: `IU`, `MG`, `ML`, `MCG`, `μg`

**Where:** `common.py:130-137` (`_UNIT_WORDS`, `_USUAL_SPELLING`), used by `has_number_or_unit` (203-220),
`units_without_quantity`, and from there by `line_confirm_numbers`.

**What:** On its own, a unit counts only when it is written exactly as in `_USUAL_SPELLING`. That set has
`mg`, `mL`, `mIU` and so on, but not `IU` (the standard abbreviation for international units), and none
of the all-caps forms that are common on printed labels and in hand-printed prescriptions (`MG`, `ML`,
`MCG`). `µg` is listed only with the micro sign U+00B5. The Greek small mu U+03BC, which is what NFKC
normalisation and most tokenisers produce, is missing. The README says `confirm_numbers` is set for a
handwritten line when "one of its readings holds a number or dose unit", and when "a unit has no number
of its own".

**Evidence** (`units.py`, `misc.py`):

```
'Vitamin D μg daily'  has_num=False lost=False      'Vitamin D µg daily' has_num=True lost=True
'Heparin IU'          has_num=False lost=False      'METFORMIN MG'       has_num=False lost=False
'Paracetamol MG BD'   has_num=False lost=False
handwritten 'Heparin IU': confirm_numbers=False
handwritten 'METFORMIN MG': confirm_numbers=False
handwritten 'Vitamin D μg daily': confirm_numbers=False
```

**Suggested fix:** Run `unicodedata.normalize("NFKC", ...)` on tokens, or add `"μg"`. Add `IU` to
`_USUAL_SPELLING`: it is upper case, so it does not collide with "iu"-like words. Accept all-caps units
when the whole line is upper case (prescription labels). At the least, list the gaps in README "Limits".

### A-06 (medium) The no-repeat-n-gram constraint stops repeated doses from being read

**Where:** `handwriting.py:20` (`NO_REPEAT = 4`), `handwriting.py:85-87`.

**What:** `generate(..., no_repeat_ngram_size=4)` sets the logit of any token that would complete an
already-generated 4-gram of tokens to −inf. Handwritten dosing lines often repeat. With this
tokenizer, "10 mg 10 mg 10 mg", "2.5 mg / 2.5 mg / 2.5 mg" and "1 1 1 1 1 1" all contain a repeated
4-gram, so the decoder is *forced* to produce something else at the third repetition. The confidence
is computed with `normalize_logits=True` over these processed scores, so the forced token's
probability is renormalised over the allowed tokens. The constraint therefore does not lower the
reported confidence the way a real doubt would.

**Evidence** (`misc.py`, using the bundled tokenizer):

```
'10 mg 10 mg 10 mg'        (['▁10', '▁mg', '▁10', '▁mg', '▁10', '▁mg'], True)   <- True: a 4-gram repeats
'2.5 mg / 2.5 mg / 2.5 mg' (['▁2.5', '▁mg', '▁/', '▁2.5', '▁mg', '▁/', '▁2.5', '▁mg'], True)
'1 1 1 1 1 1'              (['▁1', '▁1', '▁1', '▁1', '▁1', '▁1'], True)
'1,000,000,000'            (['▁1,000', ',000,000'], False)
```

The ban is deterministic in transformers' `NoRepeatNGramLogitsProcessor`, so the exact sequence cannot
be emitted. I did not render such a line and run it end to end.

**Suggested fix:** Use `repetition_penalty` or a length-normalised loop guard instead (for example, stop when
the last 8 tokens repeat 3 times), or raise the n-gram size to 6 or more. Compute the confidence from
`normalize_logits` on the *raw* logits (`output_logits=True`), so that banned continuations lower the
confidence.

### A-07 (medium) A missing checkpoint quietly downloads weights that were not fine-tuned

**Where:** `orientation.py:131-133` (`pretrained=not have`), `handwriting.py:55-67` (falls back to
`HW_NAME` with `local_files_only=False`).

**What:** If `orientation.pt` is missing (`Scanner(model_root=...)` with an incomplete folder, a broken
install, or a wrong `OCR_MODEL_ROOT`), `load_orient` builds docTR's model with `pretrained=True`, and
docTR downloads its *own* weights, which were not fine-tuned. If `handwriting_v1/config.json` is missing,
`HandwritingReader` loads `microsoft/trocr-small-handwritten` from the Hugging Face Hub, which is also
not fine-tuned. In both cases the scanner runs on with a different model and gives no warning. This
contradicts the README ("Nothing is downloaded at run time", "docTR's download cache and the Hugging
Face cache are never used"). It is also inconsistent with `scriptclf.load_clf` and `models.load_det/rec`,
which raise. The HTTP server's `v2_problem()` checks the files first, so this affects the Python API and
the CLI.

**Evidence** (`fallback.py`, with the download functions stubbed so that nothing is fetched):

```
load_orient(missing) -> RuntimeError blocked download
docTR asked to fetch: ['https://doctr-static.mindee.com/models?id=v0.8.1/mobilenet_v3_small_page_orientation-8e60325c.pt&src=0']
HandwritingReader(model_root=<empty dir>) asks transformers for: [('microsoft/trocr-small-handwritten',
  {'use_fast': False, 'local_files_only': False, 'revision': 'b4648cfa171985a6745f37ddd637e98c0da958ac'})]
```

**Suggested fix:** Raise `FileNotFoundError` when the bundled checkpoint is missing, or make the fallback an
explicit opt-in (`allow_download=False` by default, `local_files_only=True`).

### A-08 (low) v1 keeps empty word readings

**Where:** `pipeline.py:203-217`.

**What:** docTR returns `""` for crops it cannot read. `OcrPipeline.run` joins them as they are. The
result has double spaces, a line made only of empty words is kept (so `text` gets an empty line), and
the empty words' low confidences count in the line mean. v2 drops whole empty lines
(`drop_empty_lines`) but keeps the double spaces and the diluted confidence. In v1, `words[].line` is
never null, unlike the README contract.

**Evidence** (`v1empty.py`, stub detector and recogniser):

```
text: 'Take  daily\n'
lines: [('Take  daily', 0.6333), ('', 0.2)]
word lines: [0, 0, 0, 1]
```

**Suggested fix:** Skip empty word texts when joining, and compute the line confidence over the non-empty
words. Apply `drop_empty_lines` in v1 as well.

### A-09 (low) An absolute filesystem path appears in `models`, including in the HTTP response

**Where:** `scanner.py:140-141` (`"handwriting": getattr(self.hw, "name", None)` with
`name = path_or_name`), `api.py:429`.

**Evidence** (`e2e.py`):
`models: {'detector': 'pretrained', 'recogniser': 'finetuned', 'handwriting': '/home/user/OCR-Scanner/src/ocr_scanner/weights/checkpoints/handwriting_v1'}`.
`POST /api/ocr` returns this as it is, which shows the server's install path to any client.

**Suggested fix:** Report `"finetuned"`, or the folder's base name and `source.json` revision, not the path.

### A-10 (low, performance) Handwriting decoding runs without the KV cache

**Where:** `weights/checkpoints/handwriting_v1/generation_config.json` (`"use_cache": false`, left over
from training), used by `handwriting.py:85`.

**What:** Each decoding step runs the decoder again over the whole prefix. The cost is quadratic in the
line length (up to `MAX_TOKENS=96`).

**Evidence** (`hwcache.py`, 2 short lines from `handwriting_note.png`; the machine was heavily loaded, so
look at the ratio):

```
generation_config.use_cache = False | config.use_cache = None False
use_cache=False: 29.58s / 26.68s      use_cache=True: 24.82s / 24.14s     (identical texts and confidences)
```

**Suggested fix:** Pass `use_cache=True` to `generate`, or set it on `self.model.generation_config` after
loading. The outputs do not change. Long lines should gain more than this short-line test shows.

### A-11 (low) v1 lines are labelled `"script": "printed"`

**Where:** `api.py:454` (`ln.get("script") or "printed"`).

**What:** The v1 pipeline does not classify script. The API docstring says so, and the line's
`confirm_numbers` is computed with `script_known=False`, yet the response says `printed`. A client cannot
tell "checked and printed" from "not checked".

**Evidence:** `_line({"text": "Name", "box": [0,0,1,1], "confidence": 0.9})` → `... 'script': 'printed'`
(`misc.py`).

**Suggested fix:** Return `"script": null` (or `"unknown"`) for v1 lines, and document it.

### A-12 (low) A zero-size image crashes

**Where:** `pipeline.py:165` (`MAX_SIDE / max(W0, H0)`), `orientation.py:141-146` (`letterbox`).

**Evidence** (`modes.py`): `Scanner().run(Image.new("RGB", (0, 0)))` → `ZeroDivisionError: division by
zero`. (`convmodes.py`): `letterbox` on 0×0 → `ZeroDivisionError`. On 0×10 → `cv2.error
(-215:Assertion failed) !ssize.empty()`. `Scanner.run` and `OcrPipeline.run` do not check the size first.
The HTTP API rejects images under 16 px; the Python API and `scan()` do not.

**Suggested fix:** At the top of `run`, raise `ValueError("empty image")`, or return an empty result.

### A-13 (low, performance and memory) Preprocessing runs at full resolution

**Where:** `scanner.py:81-91, 99`.

**What:** `to_rgb`, `np.asarray`, `O.upright` (a copy for each turn) and `O.deskew` → `O.rotate` all
work on the full-resolution input. The 2400 px reduction happens only later, inside `OcrPipeline.run`.
For a 48 MP photo with deskew on, the rotation alone takes about 1.15 s (on the loaded machine) and
writes a 160 MB array. With the input image, its RGB copy, the array and the turned copy, peak memory
holds several copies of 140 MB or more each.

**Evidence** (`misc.py`): `rotate 48MP by 3 deg: 1.15 s, out (6410, 8303, 3) 160 MB`.

**Suggested fix:** Reduce the image to `MAX_SIDE` once at the start of `Scanner.run` (orientation already
letterboxes to 512 px, and deskew estimates at 700 px), and keep the scale for any mapping back to the
input.

### A-14 (low, suspected) `warnings.catch_warnings()` is not thread-safe in the server

**Where:** `api.py:396-397`.

**What:** `catch_warnings` saves and restores the process-global `warnings.filters`. Under waitress
(8 threads), two uploads decoded at once can restore the filters out of order, so the "error" filter for
`DecompressionBombWarning` can stay on for the whole process or be lost. The impact is small, because
the code's own pixel limits (50 MP / 25 MP) are below Pillow's warning threshold (89 MP). This is
reasoning only; I did not reproduce it.

**Suggested fix:** Drop the `catch_warnings` block and rely on the explicit pixel checks, or set
`Image.MAX_IMAGE_PIXELS` once at start-up.

### A-15 (low, informational) Safety of model loading

`torch.load(...)` at models.py:247, orientation.py:135 and scriptclf.py:293 does not pass
`weights_only=True`. It is safe only because torch is pinned to 2.15.0, where that is the default
(since 2.6). The page scanner's `.joblib` files under a user-supplied `model_root` / `OCR_MODEL_ROOT`
(`pipeline.load_scanner_model` → `page.infer._load` → `joblib.load`) are pickles, so whoever controls
that folder can run code. **Fix:** pass `weights_only=True` explicitly, and document that `model_root`
must be trusted.

### A-16 (low) `preprocessing` keys are not always present

`flip_check` is set only when orientation is on (`scanner.py:95-97`). With `Scanner(orientation=False)`
the key is missing, though the README lists it among the `preprocessing` keys. The HTTP API normalises
this (`_preprocessing`), but the Python result does not.
**Fix:** always set `flip_check` (null when not run).

---

## Checked and found correct (no finding)

- `page.convert.to_rgb` through `pipeline.to_rgb` on HSV, LAB, YCbCr, CMYK, I;16, I;16B, I (8-bit and
  16-bit values) and F 0..1: the result matched the L reference exactly (`convmodes.py`, mean |diff| 0.0).
- Deskew sign: page turned ±2/5/12 degrees → estimate and applied angle are exactly the opposite
  (`deskew.py`).
- `rect_crop` turns the crop upright and keeps the text left to right for line angles from −60 to 60
  degrees, for single words and multi-word lines (`rectcrop2.py`).
- `prep_line` and `scriptclf.prep` handle 1×1, 2×500, 500×2, 300×8000 and 2-D inputs (`preps.py`).
- The number and unit regexes run in linear time on 40,000-character adversarial tokens (`redos.py`).
- docTR's detection predictor removes the aspect-ratio padding (`_remove_padding`), so boxes are not shifted.
- The flattened-page → photo homography in `pipeline.run` is in the right direction (`homography(page, q)`).
- Orientation class mapping and `upright`: `photo_page.jpg` turned 0/90/180/270 degrees gives
  quarter_turns 0/1/2/3 and the same correct text each time (`turns.py`).

### End-to-end image-mode and size table (`modes.py` → `modes.log`, real v2 Scanner, `printed_receipt.png`)

| Input | Text |
|---|---|
| RGB, L, CMYK, YCbCr, HSV, LAB, I;16, I;16B, F 0..1, LA, PA | `CITYCLINIC PHARMACY / PARACETAMOL.500 MG / TOTAL 12.50` (all the same) |
| 1 (bilevel) | `... PARACETAMOL ! 500 MG ...` (recogniser difference, not a code bug) |
| P (palette, 256-colour quantised) | `... PARACETAMOL500 MG ...` (recogniser difference) |
| inverted (white on black) | `... PARACETAMOL 500 MG ...` (read) |
| 16×16, 1×1, blank 1000², black 800×600, 3000×20, 20×3000 | `''` (no crash) |
| 0×0 | `ZeroDivisionError: division by zero` (A-12) |

(The "RGBA transparent bg" case in `modes.py` was a faulty test input, an opaque black band with no
text, so it is left out.)

## Hypotheses for testers

1. **Tilted pages:** photograph or rotate a printed medication list by 1.5, 2, 3 and 5 degrees (deskew
   off). Expect lines split in two from about 1.5 degrees, and words of neighbouring lines merged from
   about 3 degrees on a page about 1000 px wide (A-01). Compare with `--deskew`.
2. **Superscripts and quotes:** "Dose 10 mg/m²", "Temp 37 °C", or a line that starts with a detached
   quote mark. The superscript may come out as its own line *before* the line (A-02).
3. **Large photos:** feed a 4000×3000 photo with no turn. Check whether `lines[].box` lands on the text
   when drawn on the original image (it will not; it is in 2400 px space) (A-03).
4. **Turned photos with the page scanner:** turn a photo 90 or 270 degrees and check `scanner.corners`
   and `words[].source_quad` against the input image (A-04).
5. **Unit spellings:** handwritten or printed "Heparin IU", "METFORMIN MG", "Vitamin D μg daily" (Greek
   mu), "FUROSEMIDE 40 MG" against "furosemide 40 mg". Expect `confirm_numbers` false or
   `has_numbers` false where the number is lost (A-05).
6. **Repeated doses in handwriting:** "10 mg 10 mg 10 mg", "1 1 1", "2.5 mg / 2.5 mg / 2.5 mg". Expect
   the third repetition to be misread (A-06).
7. **Incomplete model folder:** `Scanner(model_root=dir)` where `dir` lacks
   `checkpoints/orientation_v1` or `handwriting_v1`, with the network blocked. Expect a download attempt
   or an error from docTR/HF, not a clear "file missing" message. With the network open, expect a
   silent run on base weights (A-07).
8. **Blank and unreadable regions in v1** (`--v1`): smudges or stamps that the detector boxes but the
   recogniser reads as "". Expect blank lines and double spaces (A-08).
9. **Lines longer than about 96 tokens of handwriting:** the reading is cut off at `MAX_TOKENS` with no
   flag. The TrOCR input is a 384×384 squash, so very long merged lines (two columns joined by
   `group_lines`) read poorly.
10. **Small, dense text on large pages:** the page is reduced to 2400 px, and then docTR reduces it
    again to its 1024 px input. Text under about 12 px high on the 2400 px page may not be detected.
11. **Bilevel, palette and other modes:** the receipt reads slightly differently as mode `1` ("PARACETAMOL
    ! 500 MG") and `P` ("PARACETAMOL500 MG") than as RGB ("PARACETAMOL.500 MG"). Fax-style bilevel
    scans and palette GIF-like PNGs are worth a set of tests (see the mode table above).
12. **Very large inputs through `scan()` or the CLI** (no 50 MP limit there, unlike the HTTP API):
    a 100+ MP image should show high memory from the full-resolution preprocessing (A-13).
13. **Inverted pages (white on black) and tiny or blank images:** see the mode table above.
14. **Concurrent HTTP uploads of large PNGs:** a stress test for A-14 (filter state) and for the 503 / Retry-After path.
