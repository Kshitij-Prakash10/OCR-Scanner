# Agent C – Test results: existing suite and real printed documents

Tester: agent C. Date: 2026-12-08. Repository state: `ec7ca0d` (no changes made to `src/` or `tests/`).
Everything below was measured in this session; numbers are reported as measured.

## 1. Environment

| Item | Value |
|---|---|
| CPU | 4 × Intel Xeon @ 2.10 GHz, no GPU, 15 GB RAM |
| Python | 3.13.18 (venv `/home/user/venv`) |
| ocr-scanner | 0.1.0, **editable install** pointing at `/home/user/OCR-Scanner` |
| torch / torchvision | 2.15.0 / 0.29.2 (torch default: 4 intra-op threads, MKL, OpenMP) |
| python-doctr | 1.1.0 |
| transformers | 4.57.1 |
| numpy / opencv-python / pillow | 2.5.4 / 5.0.0.93 / 12.3.0 |
| scikit-learn / rapidfuzz / pytest | 1.9.1 / 3.14.7 / 9.2.0 |

**Load caveat:** another tester agent ran CPU-heavy jobs at the same time. Load average was 6–14 on 4 CPUs
during all measurements. All accuracy numbers are unaffected, but **all runtimes are inflated and noisy** and
cannot be compared with the README's "2 to 5 s per page on 4 CPU cores". See §6.1 for the threads finding.

## 2. Existing test suite

Command: `cd /home/user/OCR-Scanner && pytest -q -rA --durations=0` (output in
`/home/user/testwork/results/pytest_full.txt`; the file was written with a shell redirect rather than `tee`, same content).

| Result | Count |
|---|---|
| passed | 464 |
| failed | 1 |
| skipped / errors | 0 / 0 |
| total | 465 |
| wall time | 1 min 42.9 s (user 2 min 16.7 s, sys 34.5 s), under the parallel load above |

Per file (passed): test_api 84, test_end_to_end 11 (+1 failed), test_joined_dose 25, test_page_scanner 35,
test_pipeline 245, test_scanner_v2 64.

pytest does not print its final `N passed, M failed` line. `pyproject.toml` sets `addopts = "-q"`, so with
another `-q` on the command line the run is at `-qq`. The counts above come from the `-rA` lines.

Slowest tests: test_cli_writes_text_and_json 17.27 s, test_runs_with_an_empty_home_and_no_network 10.77 s,
test_cli_options_and_v1 7.44 s, test_a_page_turned_by_90_degrees_is_turned_back 7.31 s,
test_end_to_end_on_a_generated_page 6.72 s.

**The one failure:**

```
tests/test_end_to_end.py:169: in test_the_installed_package_works_from_outside_the_repository
>       assert not where.startswith(REPO + os.sep), where  # the installed copy, not this checkout
E       AssertionError: /home/user/OCR-Scanner/src/ocr_scanner/__init__.py
E       assert not True
```

Cause: the venv holds an *editable* install (`__editable__.ocr_scanner-0.1.0.pth`). From an unrelated folder the
import succeeds but resolves to the checkout. The test skips only when the import fails, so an editable install
makes it fail instead of skip. This comes from the environment, but it is also a test weakness: `pip install -e .`
is a common developer setup, and the test should skip in that case, not fail.

The `ERROR ocr_scanner.server ... RuntimeError: out of memory` and
`WARNING ... Page detection failed (RuntimeError: bad quad)` lines in the output are log captures from tests
that **passed** (test_flags_do_not_leak_when_reading_fails and
test_a_failure_inside_detection_is_logged_not_swallowed). They inject those errors on purpose.

## 3. Datasets (74 images)

All real images come from **test splits**. The README says the printed recogniser was fine-tuned on
FUNSD + SROIE + CORD, and its own printed CERs are on held-out test splits. I could not check which split
repo-trial trained on.

| Dataset | Source (exact id / URL) | Split, rows used | Images | GT used | Licence (as known) |
|---|---|---|---|---|---|
| FUNSD (scanned forms) | `nielsr/funsd`, config `default`, via `https://datasets-server.huggingface.co/rows?dataset=nielsr/funsd&config=default&split=test` | test, rows 0–19 | 20 | `words` + `bboxes`, regrouped into visual lines (vertical overlap), sorted by x | FUNSD: non-commercial research/education; the HF card states none |
| SROIE 2019 (scanned receipts) | `rth/sroie-2019-v2`, config `default`, split `test` (347 rows) | test, 20 rows evenly spaced (0, 17, 34 … 329) | 20 | `objects.text` (ICDAR SROIE line transcripts, **all upper case**), regrouped into lines | ICDAR SROIE: research use; no licence tag on the HF repo |
| CORD v2 (receipt photos) | `naver-clova-ix/cord-v2`, config `default`, split `test` (100 rows) | test, rows 0, 5, 10 … 95 | 20 | `ground_truth.valid_line[].words[]`, grouped by CORD `row_id`, rows by mean y, words by x | CC-BY-4.0 |
| DocLayNet (clean, digital-born printed pages, 1025×1025 renders) | `docling-project/DocLayNet-v1.1`, config `default`, split `test` | test; pages without Picture/Table/Formula, ≥80 words; rows 0028, 0401, 1601, 1602, 2001, 2802, 3200, 3202, 4002 | 9 | `pdf_cells[].text` (PDF text layer) in file order | CDLA-Permissive-1.0 (DocLayNet); HF tag says "other" |
| Bundled samples | `src/ocr_scanner/samples/*` (4) + `tests/data/synthetic_photo_200004.png` | – | 5 | transcribed by hand by me from the images | synthetic, repository |

Two downloaded DocLayNet pages were excluded and moved to `/home/user/testwork/data/doclaynet_excluded/`:
row 0024 has a garbled text layer (font-encoding garbage) and row 4001 is a Chinese patent.

Known ground-truth limits, which affect the strict metrics:
- **SROIE GT is upper case** even where the receipt prints mixed case. The case-sensitive CER (0.255) is not
  meaningful for SROIE. Use the relaxed numbers.
- **CORD** annotates only `valid_line` text. Other printed text on the receipt (some header and footer lines;
  CORD also blurs some regions) is not in the GT, so precision is underestimated.
- **DocLayNet** GT is the PDF text layer. On rows 3200/3202/2802 (a scanned 1960s manual) that layer is itself old OCR
  ("NAVWEPS m-60T-30", "00-8OT-RO"). It contains invisible text (row 0028: "afkljdf aojvoaipdddd"), LaTeX-like
  tokens (`W$_{ij}$`) and duplicated cells (row 3200). The GT follows the PDF's column-wise order, so
  two-column pages are where reading order dominates the strict CER.
- FUNSD/SROIE line order is rebuilt from boxes. Multi-column forms therefore merge in the GT just as in the
  output, but not always the same way.

Data: `/home/user/testwork/data/{funsd,sroie,cord,doclaynet,bundled}/<id>.{jpg|png}` with `<id>.gt.json`.
Download script: `/home/user/testwork/scripts/agentC/download.py` (run with `python -I`).

## 4. Method

- Script: `/home/user/testwork/scripts/agentC/evaluate.py VARIANT [subset]` (run with `python -I`). It loads models
  once per variant and runs `model.run(ImageOps.exif_transpose(Image.open(p)))`.
- Variants:
  - `v2` = `Scanner()` (defaults) on all 74 images.
  - `v2_noscanner` = `Scanner(page_scanner=False)` and `v1` = `OcrPipeline.load()` (defaults, page scanner on), each on
    a subset of 23 images: 4 per real dataset, the 5 bundled images, and the 2 CORD images where v2 used the scanner crop
    (list in `scripts/agentC/subset.txt` + `subset_scanner.txt`).
- `torch.set_num_threads(1)` for all scored runs (env `AGENTC_THREADS=1`; reason in §6.1).
- Metrics (rapidfuzz `Levenshtein`):
  - `CER (ws)`: whitespace runs (including newlines) collapsed to one space, case-sensitive.
  - `CER relaxed`: the same plus lower case.
  - `CER order-free`: lower-cased words sorted alphabetically on both sides, which removes reading-order effects.
  - `WER` and `WER relaxed`: word-level Levenshtein over whitespace tokens.
  - BoW recall/precision: multiset intersection of tokens, case-sensitive and relaxed, plus a variant with
    punctuation stripped from word edges.
  - `cer_raw`: no normalisation, newlines kept. It is in the JSONL and CSV but not discussed here.
- Invariants checked on every result (in `check_invariants`):
  - strict JSON serialisable; `text == "\n".join(line texts)`;
  - `len(confidences) == len(lines)` and `confidences[i] == lines[i].confidence`;
  - line, word and detection confidences finite and in [0, 1]; `low_confidence == (confidence < 0.5)`;
  - `script ∈ {printed, handwritten}`; booleans are bool; `handwritten_share ∈ [0, 1]`;
    handwritten lines carry `printed_text`;
  - every `lines[i].words` index is valid, appears in only one line, and has `words[w].line == i`;
    every non-null `words[j].line` points to a line that contains j;
  - line and word boxes well-formed, not inverted, inside `page.width × page.height` (±0.5 px);
    no empty line text;
  - preprocessing / scanner / page keys present; `page.is_scanner_crop == scanner.used`.
  - Informative only: a word box not inside its line box; a printed line's text ≠ its joined word texts;
    `source_quad` outside the turned input; page aspect ≠ input aspect without crop.
- Outputs:
  - raw per-image records: `/home/user/testwork/results/agentC_results.jsonl` (120 records);
  - full raw results: `/home/user/testwork/results/agentC_raw/<variant>/<id>.json`;
  - CSV summary: `/home/user/testwork/results/agentC_summary.csv`;
  - aggregate tables: `/home/user/testwork/results/agentC_summary.md`;
  - failure analysis: `/home/user/testwork/results/agentC_failure_analysis.txt` (`scripts/agentC/analyse.py`);
  - thread timing: `/home/user/testwork/results/agentC_timing_threads.json`.

## 5. Results

### 5.1 v2 (default `Scanner()`), all 74 images. Values are mean / median.

| Dataset | n | CER (ws) | CER relaxed | CER order-free | WER | WER relaxed | BoW recall (relaxed) | BoW precision (relaxed) | runtime s (1 thread, loaded box) | mean line conf |
|---|---|---|---|---|---|---|---|---|---|---|
| FUNSD | 20 | 0.125 / 0.091 | 0.123 / 0.090 | 0.216 / 0.186 | 0.349 / 0.310 | 0.346 / 0.308 | 0.721 / 0.740 | 0.760 / 0.789 | 16.27 / 16.51 | 0.825 / 0.841 |
| SROIE | 20 | 0.255 / 0.237 | 0.035 / 0.028 | 0.091 / 0.085 | 0.408 / 0.409 | 0.126 / 0.106 | 0.907 / 0.923 | 0.904 / 0.921 | 9.80 / 8.60 | 0.900 / 0.913 |
| CORD | 20 | 0.144 / 0.063 | 0.143 / 0.063 | 0.129 / 0.054 | 0.316 / 0.193 | 0.313 / 0.193 | 0.919 / 0.977 | 0.840 / 0.872 | 9.29 / 10.74 | 0.888 / 0.912 |
| DocLayNet | 9 | 0.337 / 0.166 | 0.335 / 0.166 | 0.132 / 0.101 | 0.486 / 0.563 | 0.485 / 0.563 | 0.834 / 0.882 | 0.892 / 0.925 | 20.25 / 21.38 | 0.906 / 0.908 |
| **All real (69)** | 69 | 0.196 / 0.152 | **0.131 / 0.055** | 0.144 / 0.113 | 0.375 / 0.327 | **0.291 / 0.196** | **0.847 / 0.910** | 0.842 / 0.875 | 12.89 / 11.61 | 0.876 / 0.886 |
| Bundled (5) | 5 | 0.023 / 0.022 | 0.019 / 0.019 | 0.071 / 0.054 | 0.196 / 0.167 | 0.176 / 0.115 | 0.824 / 0.885 | 0.872 / 0.900 | 7.05 / 6.50 | 0.856 / 0.896 |

BoW recall with punctuation stripped from word edges, all real: 0.866 / 0.926. By dataset: FUNSD 0.749, SROIE 0.932,
CORD 0.921, DocLayNet 0.856 (means).

For reference, the README gives printed page CERs of 0.099 / 0.102 / 0.118 (FUNSD / SROIE / CORD). Here the relaxed
CERs are 0.123 / 0.035 / 0.143. Ground-truth construction and line order differ from repo-trial's evaluation, so the
two sets are **not directly comparable**.

Runtime for v2 over all 74 images (1 torch thread, loaded machine): mean 12.50 s, median 11.35 s,
min 5.20 s, max 33.93 s. Model load took 4.3 s. Peak RSS of the evaluation process was 2,344 MB after 74 images
(README: about 1.5 GB, up to about 2 GB while reading).

### 5.2 Variant comparison on the common subset (23 images), mean / median

| Variant | CER relaxed | CER order-free | WER relaxed | BoW recall | BoW precision | runtime s |
|---|---|---|---|---|---|---|
| v2 (`Scanner()`) | 0.138 / 0.042 | 0.142 / 0.114 | 0.322 / 0.169 | 0.840 / 0.892 | 0.835 / 0.885 | 11.70 / 9.43 |
| v2, `page_scanner=False` | 0.127 / 0.040 | 0.142 / 0.114 | 0.308 / 0.167 | 0.836 / 0.892 | 0.831 / 0.885 | 7.65 / 6.58 |
| v1 (`OcrPipeline.load()`) | 0.176 / 0.053 | 0.177 / 0.141 | 0.365 / 0.231 | 0.795 / 0.885 | 0.788 / 0.869 | 9.45 / 6.43 |

Paired per image (relaxed CER):
- **`page_scanner=False` vs default:** the text is identical on 21 of 23 images. These are the images where the
  default pipeline did not keep the crop. The scanner crop was kept on only 2 of the 74 v2 images:
  - cord_test_035: worse with the crop, 0.348 vs 0.028 without (see §6.3).
  - cord_test_065: better with the crop, 0.056 vs 0.111.
- **v1 vs v2:** equal on 18 images.
  - v2 better on turned_page (0.831 vs 0.015: v1 cannot turn pages, as the README says) and handwriting_note
    (0.093 vs 0.019).
  - v1 better by less than 0.01 on funsd_test_15, sroie_test_069 and funsd_test_00. On those, the handwriting route
    in v2 changed a few lines.
- The runtime columns ran at different times under changing load. Only the rough direction holds; see §6.1.

### 5.3 Ten worst v2 cases (by relaxed CER)

| # | Image | CER relaxed | CER order-free | WER relaxed | BoW R / P | Lines out / GT | Main cause |
|---|---|---|---|---|---|---|---|
| 1 | doclaynet_test_4002 | 0.732 | 0.165 | 0.944 | 0.892 / 0.804 | 60 / 203 | two-column page read across columns |
| 2 | doclaynet_test_3202 | 0.684 | 0.048 | 0.851 | 0.936 / 0.961 | 48 / 134 | two columns merged line by line |
| 3 | doclaynet_test_2802 | 0.635 | 0.101 | 0.785 | 0.882 / 0.939 | 51 / 133 | two columns merged |
| 4 | doclaynet_test_3200 | 0.601 | 0.181 | 0.727 | 0.787 / 0.891 | 50 / 155 | two columns merged; equations; noisy GT |
| 5 | cord_test_080 | 0.477 | 0.116 | 0.667 | 0.933 / 0.737 | 11 / 7 | prices split from their items; noise lines |
| 6 | cord_test_050 | 0.474 | 0.557 | 1.571 | 0.500 / 0.241 | 14 / 6 | garbage from background; misread numbers |
| 7 | funsd_test_19 | 0.394 | 0.507 | 0.787 | 0.532 / 0.441 | 24 / 22 | degraded fax; large bold/handwritten text |
| 8 | cord_test_035 | 0.348 | 0.028 | 0.522 | 1.000 / 0.958 | 11 / 7 | scanner crop skewed rows, so prices sit on the wrong items |
| 9 | cord_test_095 | 0.344 | 0.128 | 0.435 | 0.957 / 0.846 | 14 / 7 | labels and values split onto separate lines |
| 10 | funsd_test_16 | 0.285 | 0.296 | 0.512 | 0.612 / 0.651 | 32 / 26 | degraded fax header; rotated/italic text |

Excerpts (GT, then v2 output; ` | ` marks a line break):

1. **doclaynet_test_4002** (patent, 2 columns)
   GT: `to thermal considerations. Further, after the processor | transitions | to | the | actual | maximum | performance | state | 306 | , then predefined periods…`
   OUT: `to thermal considerations. Further, after the processor based upon thermal considerations to operate at the | transitions to the actual maximum performance state highest state of performance without a failure. In one em- | 306, then predefine…`
2. **doclaynet_test_3202**
   GT: `Obviously, spark ignition timing is an impor- | tant factor controlling the initial rise of pres- | sure in the combustion chamber.`
   OUT: `Obviously, spark ignition timing is an impor- Denotation offers the possibility of immedi- | tant factor controlling the initial rise of pres- ate destruction of the powerplant. The nor- | …`
   The words themselves are almost all right: order-free CER is 0.048.
3. **doclaynet_test_2802**
   OUT: `certain type of operation. Of course, the afterburner and very high temperatures can be | effect on service life of any particular load tolerated. The combustion of fucl in the after- | …`
4. **doclaynet_test_3200**
   GT: `NAVWEPS m-60T-30 | BASIC AERODYNAMICS | It is derived from the relative pressure and …`
   OUT: `NAVWEPS 00-B07-80 | BASIC AERODYNAMICS | existing on the surface. Of course, the ve- It is derived from the relative pressure and | locity distribution, and resulting pressure dis- velocity distribution. | …`
5. **cord_test_080**
   GT: `1 Viet Milk Coffee 25,000 | +Ice | +M | Subtotal 25.000 | Total 25.000 | CASH 25.000 | Kembalian 0`
   OUT: `- - : | 25.000 | 1 Viet Milk Coffee | +Ice | +M | 25.000 | Subtotal 25.000 | Total | CASH 25.000 | 0 11 | Kembalian`
6. **cord_test_050**
   GT: `1 Superice Cauburry 17,727 | SubTulal: 17,727 | PB1: 1,773 | Total: 19,500 | Lash: 100,000 | Change: 80,500`
   OUT: `- - - | 2 | 7 | a | - | 1 SpuFrice Cadburry 17,727 | SubTutal: 17,727 | nr4 | rol: 1,773 | Total: - . 19,500 . . | n 2 | Lash: 100,00@ |  PAn | Chiange: 60,300`
   80,500 was read as **60,300**, and 100,000 as 100,00@.
7. **funsd_test_19**
   GT: `JUN 05 97 02:00 PM LOEWS CORP P. 1/ 6 | LOEWS | CORPORATION | …`
   OUT: `JUN 05 '97 02:00PM LOEWS CORP LEGAL P.1/6 | CORPGRATION LOEWS | … | Secretary & Goneral Counsel EAX | …`
   The GT also has OCR-like junk lines here ("DIRAYDOTIG DISAISONICAR").
8. **cord_test_035**
   GT: `2 TWIST DONUT 18,000 | 1 BANANA DONUT 11,000 | 1 CREAMCHEESE BREAD 13,000 | 1 FRANKFRUT SAUSAGE ROLL 12,000 | TOTAL 54,000 | CASH 104,000 | CHANGE 50,000`
   OUT: `:22 | 18,000 | 2 TWIST DONUT 11,000 | 1 BANANA DONUT 13,000 | CREAMCHEESE BREAD 12,000 | 1 SAUSAGE ROLL | 1 FRANKFRUT | 54,000 | TOTAL 104,000 | CASH 50,000 | CHANGE`
   Every price is attached to the wrong item, and TOTAL reads 104,000.
9. **cord_test_095**
   GT: `… TOTAL 56,181 | TAX 10.00 % 5,618 | GRAND TOTAL 61,799 | TUNAI 62,000 | KEMBALI 201`
   OUT: `… | 56.181 - | TOTAL | 5,618 | TAX 10.00 % | 61,799 | GRAND TOTAL | 62,000 | TUNAI | 201 | KEMBALI | Tecial Kacil`
10. **funsd_test_16**
    GT: `04/ 14/ 99 18: 36 FAX 206 623 0594 … | TELEPHONE (206) 623 7293 FACSIMILE (206) 623- 0594`
    OUT: `01/14/99 18:36 FAX 206 823 0594 … | x30: FIETH AVENUE, SOITE ag00 * SEATTLE, WA 98101 | TRLEPHONE (a06) 623-7292 PACSIMILE (206) 623-0394`

### 5.4 Invariant violations

- **v2 and v2 no-scanner (97 results): 0 violations.** All README contract checks above held on every image: words↔lines
  cross-references, boxes inside the page, confidences in [0, 1], `low_confidence` consistent, `len(confidences)`, the
  `text` join, `is_scanner_crop == scanner.used`, and strict JSON.
- **v1 (`OcrPipeline.run`): 3 results contain a line with empty text:**
  - funsd_test_10, line 18
  - funsd_test_15, line 26
  - sroie_test_069, line 1

  Cause: a word recognised as `""` forms a line of its own. v2 removes such lines (`drop_empty_lines`); v1 does not.
  As a result the v1 `text` (also the CLI's `--v1` output) contains blank lines. The README describes `text` as
  "one line per text line" for both pipelines, so this is an inconsistency between v1 and v2.
- Informative (not README violations), v2:
  - **14 words with empty text** across 6 images (12 in FUNSD, 1 SROIE, 1 CORD). 6 have `line: null` (allowed by the
    README).
  - 8 empty words sit **inside** non-empty lines, which produces double or trailing spaces in line text, e.g.
    `'IND/LOR NO: OF S  IND/LOR NO: OF'`, `'DATEFORWARDEDTO PROMOTION SERVICES: 2l0/37 '`, `' PAn'`, `' 1'`.
- No word box fell outside its line box. No `source_quad` fell outside the (turned) input. Page aspect matched the input
  wherever no crop was used.

### 5.5 Crashes / exceptions

None. 0 exceptions in 120 runs (74 v2, 23 v2 no-scanner, 23 v1). Inputs included CORD photos of up to 2304×4096
(downscaled by the pipeline's `MAX_SIDE` = 2400) and PNGs with alpha.

## 6. Observed failure patterns

### 6.1 CPU threads: severe slowdown under contention (performance)

With torch's default 4 threads on a 4-CPU machine shared with other jobs, `Scanner().run` took **158.8 s, 217.8 s
and 198.7 s** on the first three FUNSD pages (754×1000). The same pages took 14.0 s, 17.6 s and 17.0 s with
`torch.set_num_threads(1)`.

Controlled re-timing, 3 images × 2 runs each in one process
(`/home/user/testwork/results/agentC_timing_threads.json`):

| threads | funsd_test_01 | sroie_test_000 | doclaynet_test_1601 | load avg |
|---|---|---|---|---|
| 1 | 16.15 / 17.02 s | 7.21 / 7.52 s | 15.65 / 15.53 s | ~3.5–4 |
| 2 | 10.00 / 10.43 s | 4.85 / 5.97 s | 10.18 / 10.10 s | ~3.5 |
| 4 | 77.87 / 62.93 s | 23.92 / 31.54 s | 50.88 / 41.92 s | ~7.4 |

The machine load also rose during the 4-thread row, so this is not a clean A/B test. Still, oversubscribing OpenMP
threads made runs 4–13× slower here. The package never sets the thread count. The HTTP server's single worker thread
inherits the default too. Because the box was never idle, the README's 2–5 s per page could not be checked.

The page-scanner stage also doubles the work in most cases. In 45 of 74 v2 runs the page was found, the crop was read
in full, and in 43 of those it was then thrown away ("the crop does not read better than the whole photo").
Mean runtime was 15.75 s for images read twice and 7.45 s for images read once. The flip check caused one more full
re-read (§6.6).

### 6.2 Multi-column pages read straight across

On every two-column DocLayNet page, lines are grouped by y across the whole page, so each output line joins a line of
the left column with the line beside it in the right column (excerpts 1–4 above). Words are read well
(order-free CER 0.048–0.18) but the text order is broken: relaxed CER 0.60–0.73 and WER 0.73–0.94. The README says
"no layout analysis", but describes `text` as "in reading order". On multi-column documents it is not.

### 6.3 Values detached from their labels; wrong price on an item (receipt photos)

On CORD photos (curved or tilted receipts), right-aligned prices often come out as separate lines, or join the
neighbouring row:
- cord_test_080: `Total` / `25.000` on separate lines.
- cord_test_095: `TOTAL` / `56.181`, `GRAND TOTAL` / `61,799`.
- cord_test_045: `1 Lemon Tea (L). 25.000 28.000`.

The worst case is **cord_test_035 with the page-scanner crop**. The crop's quad was inaccurate (corners
`[[58.7,6.2],[845.9,50.9],[810.1,1116.6],[19.2,990.9]]` on an 864×1296 photo). It tilted the rows, and every price was
attached to the item below. The output says `TOTAL 104,000` and `CASH 50,000`; the receipt says TOTAL 54,000,
CASH 104,000. The crop was kept because its mean word confidence was higher (0.974 vs 0.918). Without the scanner the
same photo reads correctly (relaxed CER 0.028). Mean recogniser confidence does not detect broken line grouping.
None of these lines was flagged low-confidence or `confirm_numbers`.

### 6.4 Missing spaces (merged words) and split words

- Output tokens equal to 2–3 consecutive GT tokens joined without a space: FUNSD 149 (of 3,393 GT words),
  SROIE 35 (2,312), DocLayNet 26 (4,791), CORD 3 (504), bundled 3.
  Examples: `CITYCLINIC PHARMACY` and `PARACETAMOL.500 MG` on the clean bundled printed_receipt.png,
  `LAZYDOG` on turned_page.png, `DATETONYO`, `NEWPORTKS`, `JALANLANGEUNING`, `KEPONGBARU`, `ORIGINAL4L`.
- Split words (a GT token = 2 output tokens): DocLayNet 52 (mostly hyphenation and math), SROIE 17, FUNSD 15, CORD 1.
- These account for much of the WER (FUNSD WER relaxed 0.346 vs CER 0.123).

### 6.5 Character confusions, digits and letters

Most frequent substitutions in near-miss words (GT → output, lower-cased):

| Substitution | Count |
|---|---|
| e→c | 70 |
| ,→. | 25 |
| ’→' | 16 |
| “→" | 15 |
| e→o | 14 |
| ”→" | 13 |
| o→0 | 8 |
| o→a | 8 |
| n→m | 7 |
| i→l | 7 |
| 5→3 | 4 |
| 8→6 | 3 |

Digit↔letter substitutions inside matched words: SROIE 9, FUNSD 5, DocLayNet 3. Some changed numbers silently:
- SROIE `955682313` → `933682313`.
- SROIE `@4.06` → `@1.06`.
- SROIE `NET AMT … 29.10` → `1910`.
- CORD `80,500` → `60,300`.
- FUNSD `623 0594` → `623-0394`, `206 623` → `206 823`.

These are printed lines. None of them got `confirm_numbers`, because that flag is for handwritten readings and for
digits misread as letters next to a unit. `has_numbers` was set.

### 6.6 Orientation

- All 69 real upright pages ended with `quarter_turns` 0. turned_page.png was turned correctly (1).
- **doclaynet_test_2001:** the orientation classifier turned an upright page by 180° (confidence 0.766, above
  `ORIENT_MIN_CONF` 0.6). The 180° flip check then turned it back (`flip_check.margin` −0.476, `flipped: true`, final
  `quarter_turns` 0). The text was fine (relaxed CER 0.063), but the page was read twice: 33.9 s, the slowest run.

### 6.7 Printed lines sent to the handwriting reader

On these printed or mostly printed documents, 102 lines were routed to the handwriting reader:

| Dataset | Lines routed | Handwriting reading kept |
|---|---|---|
| FUNSD | 73 | 27 |
| SROIE | 16 | 7 |
| CORD | 8 | 2 |
| DocLayNet | 5 | 0 |

The handwriting reading sometimes made **printed numbers worse**:
- sroie_test_000: printed `193.00` (correct, matches the GT total) was replaced by handwritten `195.00`
  (confidence 0.534; `confirm_numbers` was set).
- sroie_test_121: `31803049` → `3180,000`.
- sroie_test_104: `MeB 293582` → `MBB 29350,000`.

On funsd_test_15 the reader hallucinated fluent text for a smeared fax line: `(Contributed by Notre Faso include
interested in the 20th century individual and independent education throughout the United`, confidence 0.2675
(flagged low-confidence). Also in funsd_test_00: `TO: George Baroody` → `TO: George Barbody`.

Over the real datasets:
- 67 lines had `confirm_numbers`: FUNSD 40, SROIE 12, DocLayNet 8, CORD 7.
- 43 lines had `low_confidence`: FUNSD 27, CORD 10, SROIE 6.

### 6.8 Dropped text

- **FUNSD:** the vertical Bates number on the right margin (e.g. `82092117`) is missing from the output on 19 of 20
  pages (exact digit-string check).
  The detector finds a tall, narrow box (about 20×100 px at x≈640–700), the recogniser returns `""`, and the word
  becomes an empty word. Rotated text inside an upright page is never read.
- GT lines with no fuzzy match (partial ratio < 60) in the output:
  - FUNSD 21/484 (Bates numbers, a column header row, smeared fax text);
  - DocLayNet 27/815 (mostly LaTeX-like GT tokens and invisible text, i.e. GT artefacts);
  - SROIE 1/572 (`PLEASE COME AGAIN` read as `COME`);
  - CORD 1/159.
- Spurious text from backgrounds and blurred regions on CORD photos (`- - -`, `2`, `7`, `a`, `nr4`, `Tecial Kacil`)
  lowers BoW precision there (0.840 mean).

### 6.9 Case and punctuation

The SROIE case-sensitive vs relaxed gap (CER 0.255 vs 0.035) comes from the GT being upper case, not from the OCR.
Typographic quotes and dashes (’ “ ” –) come out as ASCII, which costs a little CER on DocLayNet.

## 7. Files

- Report: `/home/user/OCR-Scanner/review/agent_C_test_results_printed.md`
- Scripts: `/home/user/testwork/scripts/agentC/`:
  - `download.py`, `evaluate.py`, `summarise.py`, `analyse.py`, `timing.py`, `profile_one.py`;
  - `subset.txt`, `subset_scanner.txt`, `run_rest.sh`.
- Results: `/home/user/testwork/results/`:
  - `pytest_full.txt`, `agentC_results.jsonl`, `agentC_summary.csv`, `agentC_summary.md`;
  - `agentC_failure_analysis.txt`, `agentC_timing_threads.json`;
  - `agentC_run_*.log` (including `agentC_run_v2_aborted_4threads.log`, the oversubscribed first attempt);
  - `agentC_raw/`.
- Data: `/home/user/testwork/data/{funsd,sroie,cord,doclaynet,bundled,doclaynet_excluded}/`

No network host was blocked. All data came from datasets-server.huggingface.co (with its asset CDN) and huggingface.co.
