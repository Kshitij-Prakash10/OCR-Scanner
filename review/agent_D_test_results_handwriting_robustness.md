# Agent D – test results: handwriting, orientation, robustness, edge cases, CLI and HTTP API

Date: 2026-12-08. Package: `/home/user/OCR-Scanner` at commit `ec7ca0d` (v2 pipeline, bundled weights). Python 3.13 venv at
`/home/user/venv`. The machine had 4 CPUs and no GPU, and another tester ran at the same time. `src/` and `tests/` were not modified.

- Scripts: `/home/user/testwork/scripts/agentD/` (`t1_handwriting.py`, `t1b_iam_no_orient.py`, `t1c_short.py`,
  `t2_orient_robust.py` + `t2b_resume.py`, `t4_edge.py`, `t5_cli.py`, `t6_http.py`, `analyze_*.py`, `common_d.py`).
- Raw results: `/home/user/testwork/results/agentD_*.jsonl` / `.csv` (listed in §9).
- Downloaded and synthesised data: `/home/user/testwork/data/<name>/`. Each folder has a `meta.json` that records the exact dataset row.

## 1. Data sources

| Name | Source (exact) | Used rows | Licence / note |
|---|---|---|---|
| IAM lines | HF `Teklia/IAM-line`, split `test`, revision `fbdad97500ce54635c0d1ba306bf535cb40656cf`, via `https://datasets-server.huggingface.co/rows` | 30 rows: `row_idx = 0, 97, 194, …, 2813` (every 97th) | Research only. The fine-tuned model was trained on this dataset's train split; I used test only. |
| Real handwritten photos | HF `rawwerks/handwriting-ocr-all`, split `train` (13 rows, all used) | rows 0–12 | CC0. 1920×1080 webcam photos of index cards. **Row 0 is mirrored** (selfie camera), so I also tested it un-mirrored. **Row 12's label does not match its image**: the image is a Ukrainian maths page, so it was left out of CER and kept as a non-English case. Rows 1 and 4 have a struck-out line that is not in the label. |
| Handwritten form fields | HF `ift/handwriting_forms`, split `test` | 10 rows: `row_idx = 0, 50, …, 450` | Handwritten DATE / CITY / STATE / ZIP on a printed form. Real handwritten digits. |
| Printed pages | HF `nielsr/funsd` test rows 0, 15 (rows 5, 10, 20 and 25 were downloaded but not used, to save time); HF `jsdnrs/ICDAR2019-SROIE` test rows 0, 120 (row 60 not used) | 4 pages | FUNSD research-only; SROIE CC BY 4.0. The FUNSD ground truth is not in reading order, so I score FUNSD by word recall only. |
| Bundled samples | `src/ocr_scanner/samples/printed_receipt.png`, `photo_page.jpg`, `turned_page.png` (turned upright with `rotate(-90)` to make the clean base), `handwriting_note.png` | 4 | Synthetic. I typed in their ground truth by hand. |
| Synthetic letter | rendered by me (Liberation Serif 34 px, 1240×1754, 14 lines with doses, dates and phone numbers) | 1 | `data/synth_pages/discharge_letter.png` |
| Handwriting fonts (for dose lines) | `raw.githubusercontent.com/google/fonts/main/ofl/{caveat/Caveat[wght].ttf, indieflower/IndieFlower-Regular.ttf, kalam/Kalam-Regular.ttf, reeniebeanie/ReenieBeanie.ttf}`, plus `NothingYouCouldDo-Regular.ttf` (OFL, local) | 5 fonts | Some of these may be among the 24 OFL fonts the reader was trained on. |

Blocked hosts: none. Every host needed was reachable. CORD v2 (`naver-clova-ix/cord-v2`) was **not used**: the datasets-server rows API
refused it ("Scan size limit exceeded"). GNHK (`staghado/GNHK-Dataset`) was **not used** because it is a single 1 GB zip.

## 2. Method

- I loaded the models **once per test process** with `Scanner()` (default options: orientation on, flip check on, page scanner on, deskew off) and reused them.
  To switch options I changed attributes on the same object: `s.do_deskew`, and `s.orient = None` for "orientation off".
- `torch.set_num_threads(2)` was used in my processes because of the parallel tester (see §8, timing).
- CER and WER: rapidfuzz Levenshtein distance divided by the reference length (characters / words).
  - Whitespace is collapsed. For IAM, "CER (norm)" also removes IAM's tokenisation spaces before punctuation (`word , word` → `word, word`), and "raw" does not. Multi-line output is joined with spaces.
  - Photos are scored lower-cased.
  - "cer_vs_clean" is the CER of a degraded or rotated page's output against the same pipeline's output on the clean page.
  - "word recall" is an order-free share of ground-truth tokens found in the output.
- Every `Scanner.run` result was checked against the README invariants (`common_d.check_invariants`):
  - `text == "\n".join(lines.text)`, and `confidences == lines.confidence`;
  - every confidence (line, word, detection score, handwriting confidence, handwritten_share) is in [0, 1];
  - `low_confidence == (confidence < 0.5)`; `script` is printed or handwritten; no empty kept lines;
  - each word index listed in `lines[i].words` has `words[j].line == i`, and each word with a non-null `line` is listed in that line;
  - line and word boxes lie inside `page.width × page.height` (±1 px); `quarter_turns` is in 0..3;
  - no numpy or non-finite values.

## 3. Results – handwriting (group 1)

### 3a. IAM test lines (30 single-line crops, default `Scanner()`)

| Measure | Value |
|---|---|
| Mean CER (norm) / raw / mean WER | **0.2859 / 0.2922 / 0.4509** (median CER 0.0812) |
| Lines **wrongly turned by the orientation stage** | **8 / 30**: six by 180° (rows 194, 388, 873, 1067, 2134, 2231), two by 90°/270° (rows 1164, 1455) |
| Flip check fired | 5 / 30. It undid the classifier's 180° error in rows 485, 970, 2328 and 2522; in row 388 it ended at 180° (wrong) |
| Output empty | 2 / 30 (rows 1164 and 1455, both turned 90°/270°) |
| Lines when not turned (22 images, 29 lines) | mean CER **0.0711**, WER 0.2002; 25 of 29 lines `handwritten`, 3 low_confidence |
| Same 30 lines, **orientation off** | CER **0.1177** (raw 0.1260), WER 0.2664; 33 of 39 lines handwritten; 1 empty (row 1455, "life .") |
| Same 30 lines pasted on a white 1800×2400 page, orientation on | CER 0.1454, WER 0.3111; 1 of 30 wrongly turned (row 1261, 180°: CER 0.854) |
| Confidence | handwritten lines mean 0.860 (min 0.380); printed-routed lines mean 0.541; Pearson r(mean line conf, CER) = −0.838 |
| `confirm_numbers` | **22 of 39 output lines flagged, although none of the 30 ground-truth lines holds a digit.** Mostly the *printed* reading of a routed line held digit-like characters ("0K8500 C lumnor …"). This follows the README rule ("any reading"), but it is a high false-positive rate. |
| Invariant violations | 0 (and 0 in the 144 runs of the two variants) |

Expected: script = handwritten and CER close to the README's IAM 0.055. Actual: **FAIL** with the default pipeline (0.286),
because of the orientation stage. Without orientation, 0.118 (most of the remaining error is two hard lines and punctuation).

Worst IAM cases (default pipeline; ground truth | output | line confidences):

| row | qt | Ground truth | Output | conf |
|---|---|---|---|---|
| 1164 | 3 | even despised failure . The ' ribald ' Londoners , who | *(empty)* | – |
| 1455 | 1 | life . | *(empty)* | – |
| 2231 | 2 | everything , when he wants to . " | `72 0/ 377770 L 77` | 0.47 |
| 1067 | 2 | The French have an inborn appreciation | `) 7 J0 L /KO U - -` | 0.51, 0.55 |
| 388 | 2 | Because of the plan That God , Who | `0#0 0 2. 0 L W / 2) C 3M0009` | 0.50 |
| 2134 | 2 | " What harm could possibly have come to Forrest | `S766 290) 2725 579:5500 26) whag 1 36) 22` | 0.35, 0.67 |
| 194 | 2 | serve Him with all your heart and with all | `C 1/ 1 41M pl fro0Y pnaN 70 1/ OMOS` | 0.12, 0.51 |
| 873 | 2 | say ; nothing an Italian would not sing ; no | `/ ou- - V pyan 90.90 40 919 os` | **0.86**, 0.37 |
| 1746 | 0 | scene . The first intimation that all was not well came when a | scene . The first automation that all was corny when a | 0.78, 0.46 |

Several pieces of garbage output carry confidences ≥ 0.5, so `low_confidence` does not flag them (row 873: 0.86).

### 3b. Real handwritten photos (`rawwerks/handwriting-ocr-all`)

| Case | Expected | Actual | |
|---|---|---|---|
| 12 photos (rows 0–11, row 0 un-mirrored) | readable, handwritten | mean CER **0.2068**, WER 0.3611; 32 of 38 lines `handwritten`; quarter_turns 0 on all | PASS (approx. README GNHK page CER 0.259) |
| row 0 as shipped (mirrored) | – | CER 0.80 (`a) phapory 2 -oyt Jl`), 2 printed lines, conf 0.43 / 0.27 | expected failure; flagged low_confidence |
| Page scanner on photos | crop when it helps | used on 3 of 13 (rows 3, 4, 9: CER 0.0, 0.167, 0.0); otherwise "crop does not read better" | – |
| row 12 (Ukrainian maths page) | non-English | 20 lines of garbage, 6 of them handwritten, conf 0.29–1.0, no crash | as expected (English only) |

Worst photos:

| row | Ground truth | Output |
|---|---|---|
| 1 | Today's handwriting OCR systems are highly | `- : OCR Today's handwriting are highly systems` (struck-out line read; words out of order) |
| 2 | By automatically learning features rather than | `leaves By automatically run rather Dearres` (line order mixed) |
| 6 | By automatically learning features rather than | `By automatically having rather than Dearres` |

### 3c. Handwritten form fields (`ift/handwriting_forms`, real handwritten digits)

| Field | Found exactly (10) | Best line routed `handwritten` | `confirm_numbers` on that line |
|---|---|---|---|
| DATE | 8 | 7 | **10 / 10** |
| ZIP | 6 | 7 | **10 / 10** |
| CITY | 7 | 7 | 9 |
| STATE | 8 | 6 | 8 |

Digit misreads, all flagged with confirm_numbers:

| row | Ground truth | Read as |
|---|---|---|
| 0 | ZIP 48504 | 48564 (line script `printed`, but routed, so flagged) |
| 100 | ZIP 37708 | 37108 |
| 250 | DATE 8/24/89 | `3/2v189` |
| 350 | ZIP 76060 | 76000 |
| 450 | ZIP 54956; DATE 9-22-89 | `5495 56`; 9-02-89 |

**PASS** for the flag: every handwritten date and ZIP line was flagged.

### 3d. Dose lines (synthesised; 12 texts × 7 fonts = 84 single-line images, about 56 px glyphs with a 40 px margin)

| Set | Text exact (default) | Text exact (orientation off) | Numbers exact default → off | Routed / handwritten (default) | confirm_numbers (default) |
|---|---|---|---|---|---|
| Printed fonts (24) | **5** | 17 | 7 → 20 | 11 routed / 4 handwritten | 13 |
| Handwriting fonts (60) | **20** | 35 | 23 → 41 | 51 routed / 39 handwritten | 51 |

- **Main cause:** on 52 of 84 of these single-line images, the orientation classifier predicts a turn with confidence ≥ 0.6. Mostly k=3, e.g. printed "Vitamin D 1000 IU" k=3 with confidence 1.0. After the turn the line becomes one-character garbage lines ("Metformin 500 mg" → `P\n0\n1\nC\n-`).
- The very short lines ("0.5 mg", "50 mcg", "50 mcq") also fail with orientation off: the detector splits large glyphs into single characters (`1 5 0 mco`). Upscaling 3× does not help.
  - Pasting the same crops onto a 1200×900 white canvas reads all 6 probes exactly, with orientation on or off (`agentD_short_lines.jsonl`).
  - Same pattern in the edge test "huge_text_400px" ("Dose 5 mg" → 7 lines of garbage, quarter_turns 3).
- **Two full handwritten prescription pages** (6 lines each; Caveat, Kalam):
  - CER 0.0216 / 0.0; all 6 lines `handwritten`, all `confirm_numbers=True`.
  - Caveat: "Rx 12/03/2026" read as `Rx 12/03/ 20266`, and "1000 IU" as `1000 IV`.
  - **PASS.**
- The README's misread example "Metformin SOO my" written in handwriting fonts is read by the handwriting reader as **`Metformin 500 my`** (4 of 5 fonts): the reader turns letters into digits. It is still flagged.
- Unsafe outcome: 15 of 84 dose images had wrong numbers and **no** `confirm_numbers`. In 7 of them every line had confidence ≥ 0.5, e.g. printed "0.5 mg" → `5 C` (conf 0.97, 0.60), and Kalam "50 mcg" → `- - S / V 2`.
- Number rules on strings (`common.line_confirm_numbers` with `FLAG_MISREAD_DIGITS`) on the 14 README examples: printed with numbers → has_numbers only; handwritten → confirm; "Omeprazole mg", "1. Omeprazole mg", "Amlodipine 5 mg and Omeprazole mg", "Metformin SOO my", "50 mcq" → confirm; "Dr L Example", "Mehta OD Clinic" → neither. **14 of 14 matched the README.**

## 4. Results – orientation (group 2)

Eight clean printed pages: funsd_0, funsd_15, sroie_0, sroie_120, sample_printed_receipt, sample_photo_page, sample_turned_page (made upright), and the synthetic letter.

| Case | Expected | Actual | |
|---|---|---|---|
| Clean pages | quarter_turns 0 | 8 / 8 qt 0 | PASS |
| rot 90 / 180 / 270 (PIL CCW) | qt 1 / 2 / 3 | **21 / 21 correct**; output identical to clean (cer_vs_clean 0.000 on all 21) | PASS |
| Raw `turned_page.png` and EXIF-raw JPEGs (edge tests) | turned back | qt 1 and 3 found, text identical | PASS |
| Small angles ±3 / ±7 / ±15°, deskew **off** | readable | mean cer_vs_clean: +3° 0.186, −3° 0.132, +7° 0.361, −7° 0.157, +15° 0.537, −15° 0.474. qt stayed 0 in 48 / 48 | degrades strongly |
| Small angles, deskew **on** | deskew_degrees ≈ −angle | 48 / 48 within 1° (e.g. −3.25, 14.5); mean cer_vs_clean: +3° 0.034, −3° 0.031, +7° 0.040, −7° 0.033, +15° 0.082, −15° 0.054 | PASS |
| Clean pages with deskew on | no change | 6 / 8 unchanged; funsd_15 −0.5° → cer_vs_clean 0.170; sroie_120 −0.5° → 0.007; photo_page 3.5° (no text change) | small harm on 1 page |
| CLI `--deskew` on 7°-rotated letter | straightened | deskew_degrees −7.0; text exact | PASS |

A skew of only 3° already costs 0.13–0.19 CER vs clean on average, and up to 0.60 on funsd_15. Much of that comes from line grouping
mixing words of neighbouring lines. On synthetic rotations deskew removes almost all of it. The README warns that deskew made real
photos worse; I did not test that on real photos.

## 5. Results – photo / degradation robustness (group 3)

The same 8 pages. Each degradation was run once per page (88 runs). In the table:

- **CER vs clean** compares against the pipeline's own clean output.
- **CER vs GT** is over the 6 pages with ordered ground truth; clean = 0.1033.
- **Word recall** is over all 8 pages; clean = 0.8194.

| Degradation | mean CER vs clean | max (page) | mean CER vs GT | mean word recall | scanner used |
|---|---|---|---|---|---|
| perspective warp on dark background (1.5× canvas) | 0.0949 | 0.632 (funsd_15) | 0.0973 | 0.847 | 4 / 8 |
| Gaussian blur r=1.5 | 0.1757 | 0.662 (funsd_0) | 0.1057 | 0.691 | 0 |
| Gaussian blur r=3 | **0.3491** | 0.894 (funsd_15) | 0.2014 | 0.504 | 0 |
| JPEG quality 10 | 0.0592 | 0.270 (funsd_15) | 0.1089 | 0.794 | 0 |
| salt & pepper 5 % | 0.1647 | 0.300 (receipt) | **0.2292** | **0.362** | 0 |
| downscale 50 % | 0.1107 | 0.420 (funsd_15) | 0.1072 | 0.730 | 0 |
| downscale 25 % | **0.3229** | 0.935 (funsd_15) | 0.1720 | 0.524 | 0 |
| upscale to 6000 px long side | 0.0197 | 0.111 (funsd_15) | 0.1043 | 0.817 | 0 |
| low contrast (grey 150 ± 0.2×) | 0.0316 | 0.121 (funsd_15) | 0.1099 | 0.830 | 0 |
| inverted (white on black) | 0.0314 | 0.145 (funsd_15) | 0.1036 | 0.845 | 0 |
| shadow (dark corner gradient ×0.3) | 0.0028 | 0.007 (sroie_0) | 0.1035 | 0.815 | 0 |

- No degradation caused a page turn (quarter_turns 0 in 88 / 88), no exception, and no invariant violation.
- The page scanner found the page in all 8 perspective photos (confidence 0.91–0.96) and used the crop on 4.
  - funsd_15 was not cropped ("crop does not read better") and read badly (0.632).
- Salt-and-pepper noise removes the spaces between words: photo_page →
  `DISCHARGESUMMARY\nAMLODIPNESMGDALY\nREVIEWIN2WEEKS\nCITYHOSPITAL`. Word recall is 0.0 although CER is 0.155. In the dose, `5 MG` became `SMG`, the digit lost, with no flag, since the line is printed.
- Synthetic large-font pages are very robust (the letter: ≤ 0.032 under every degradation). The FUNSD scans (small, noisy type) are fragile under blur and downscaling.

## 6. Results – edge cases through the Python API (group 4)

All cases ran without an exception (`agentD_edge.jsonl`). Times are under shared load.

| Case | Expected | Actual | |
|---|---|---|---|
| blank white 1000×1400 | no text | `''`, 0 lines, 3.4 s | PASS |
| all black | no text | `''`, 3.0 s | PASS |
| 1×1, 15×15, 16×16 noise | no crash | `''` each (about 3.2 s) | PASS |
| 12000×20 strip with text | no crash | `''`, quarter_turns **3**, page 4×2400 | PASS (no crash; text lost) |
| L, LA, P, CMYK, I;16, F, 1-bit | same as RGB (CER 0.039) | 0.039 for L/LA/P/CMYK/I;16/F; 0.059 for RGBA transparent and 1-bit | PASS |
| RGBA, transparent background, black under alpha | white paper | read correctly (0.059) | PASS |
| EXIF orientation 6 / 8, raw pixels via `Scanner.run` | README: caller applies EXIF | orientation model turned it anyway (qt 1 / 3), text identical | PASS |
| EXIF 6 / 8, via `scan()`, CLI and HTTP | EXIF applied | qt 0, text identical | PASS |
| animated GIF (2 frames) | first frame | read frame 0 (CER 0.039) | PASS |
| numbers only (120/80, 3.14159 2.5 0.5, phone, date) | read; has_numbers; printed → no confirm | exact; has_numbers 4/4; confirm 0/4 | PASS |
| Hindi / Chinese / Arabic | English only, no crash | garbage (`Gar500 facfar`, `SKMY 500 7`, `@lo 500 slg3`). Hindi and Chinese lines conf 0.24–0.44 (low); Arabic line 2 conf 0.54; Arabic line 1 `alell 4)0` got confirm_numbers. "500" kept in all three | PASS (no crash) |
| 8 px text | – | exact | PASS |
| 400 px text "Dose 5 mg" | read | `- -\n1\n-\nLO\nS\n1\n-` (qt 3) | **FAIL** (see 3d) |
| yellow text on blue | read | correct, plus a phantom line `1` (handwritten, conf 0.3295, confirm True) | minor |
| random noise 800×800 | no text | `''` | PASS |

A phantom handwritten "1" line with the same confidence (0.3295) also appeared on the 400 px text: the handwriting reader invents a digit on near-empty crops.

## 7. Results – CLI (group 5) and HTTP API (group 6)

### CLI (`agentD_cli.jsonl`, `agentD_cli_part2.jsonl`): 16 of 16 cases as expected

| Case | Expected | Actual | |
|---|---|---|---|
| missing file | exit 2 | 2, `no such file` | PASS |
| non-image text file / truncated JPEG | exit 2 | 2, `cannot read … as an image: …` | PASS |
| directory as image | exit 2 | 2, but message says "no such file" for an existing directory | PASS (wording) |
| no arguments; `serve --port 70000` | exit 2 | 2 (argparse) | PASS |
| `--json -` | valid JSON on stdout, no text | parses; has pipeline=v2 and image | PASS |
| `--text out --json file` | nothing on stdout | stdout empty, files written | PASS |
| `--no-scanner` | scanner stage disabled | reason "scanner stage disabled" | PASS |
| `--no-handwriting` | printed only | all lines printed, models.handwriting null | PASS |
| `--v1 --deskew` | v1, note on stderr | pipeline v1; `--deskew needs the v2 pipeline and is ignored`; v1 lines with numbers listed for checking | PASS |
| `--deskew` on 7° letter | straightened | −7.0°, exact text | PASS |
| handwritten prescription page (no flags) | check-numbers notes on stderr | 6 lines listed | PASS |
| `--quiet` | no notes | no notes, **but transformers' "Loading checkpoint shards" progress bars still go to stderr** | PASS (noisy) |
| EXIF-6 JPEG | EXIF applied | qt 0 (the CLI calls `exif_transpose`) | PASS |
| `python -m ocr_scanner missing.png` | exit 2 | 2 | PASS |

### HTTP API (Flask test client, `agentD_http.jsonl`; plus a real `ocr-scanner serve` on 127.0.0.1, `agentD_http_server.jsonl`)

| Case | Expected | Actual | |
|---|---|---|---|
| GET /api/ocr/status before and after first read | available, v2 | `available: true, pipeline v2, loaded false → true` | PASS |
| valid JPEG / PNG / WebP / lossless WebP / PNG named .txt | 200 | 200, text correct, response invariants OK | PASS |
| RGBA PNG, I;16 PNG, CMYK JPEG, EXIF-6 JPEG, 90°-rotated PNG | 200 | 200, same text; EXIF qt 0; rotated qt 1 | PASS |
| missing field / no body / empty file | 400 | 400 JSON | PASS |
| non-image, truncated PNG / JPEG | 400 | 400 "file is not a readable image" | PASS |
| GIF, BMP, TIFF | 400 | 400 "must be a JPEG, PNG or WebP" | PASS |
| > 10 MB (random 10.1 MB; 12 MB body; real 12.0 MB PNG) | 413 | 413 JSON | PASS |
| 15×15, 16×15 / 16×16 | 400 / 200 | 400 / 200 | PASS |
| 12000×600 / 12001×601 / 12000×20 PNG | 200 / 400 / 400 | 200 / 400 "too many pixels" / 400 "too narrow" | PASS |
| JPEG 8000×7000 (56 MP) / 7000×7000 (49 MP) | 400 / 200 | 400 / 200 | PASS |
| decompression-bomb PNG headers 60000² and 11000² (74-byte files) | 400 | 400 "image has too many pixels", in under 0.01 s | PASS |
| complete 5000×5000 PNG (35 kB) / 5001×5000 | 200 / 400 | 200 / 400 | PASS |
| scanner=1 & deskew=1; `true` / `yes` | 200 | 200, deskew_requested true | PASS |
| scanner=2, deskew=abc | 400 | 400 | PASS |
| GET / PUT / DELETE /api/ocr; POST /api/ocr/status | 405 | 405 JSON with Allow header | PASS |
| unknown path | 404 | 404 JSON | PASS |
| foreign Origin / same Origin | 403 / 200 | 403 / 200 | PASS |
| foreign Host header | 421 | 421, **text/plain** (not JSON) | PASS (see §8) |
| **2 concurrent requests** (test client and real server) | task expectation: 503 + Retry-After | **both 200**: the second waits (7.9 s and 15.4 s) | FAIL vs expectation (as `api.py` is designed: up to `MAX_WAITING=3` held) |
| 5 concurrent (test client) / 6 concurrent (real server) | some 503 | 2 / 3 answered 503 with `Retry-After: 10` at once; 3 answered 200 at 7.6, 15.1 and 22.7 s | PASS |
| 33 MB body to the real server | 413 JSON | **connection reset** (waitress `max_request_body_size` 32 MB) | minor |

## 8. Contract violations vs README, and observed failure patterns

Invariant checks over **571 `Scanner.run` results, and over every HTTP response with status 200 (checked with `check_response`), found no violations**:

- `words[i].line` is consistent;
- boxes lie inside `page`;
- confidences are in [0, 1];
- `low_confidence == conf < 0.5`;
- no numpy types;
- `text` and `confidences` are consistent.

There were **no crashes or exceptions** in any test; no tracebacks to report.

### Contract and documentation discrepancies

1. **Boxes vs input pixels for large inputs.** The README says boxes "match the input image only when `quarter_turns` and `deskew_degrees` are 0".
   - Inputs over 2400 px are reduced first (`pipeline.MAX_SIDE`). Examples: a 4524×6000 input gives `page` 1809×2400, and a 7000×7000 HTTP upload gives page 2400×2400, both with qt 0 and deskew 0.
   - So boxes do not match input pixels then. They are consistent with `page`.
   - The undocumented `source` key and `words[].source_quad` hold the input-pixel geometry.
2. **Two concurrent HTTP requests do not get 503.** The README says only "503 when the server is busy". The actual rule (up to 3 held, a wait of up to 60 s, then 503 with Retry-After 10) is documented only in `api.py`.
3. **Not all errors are JSON.**
   - The foreign-Host 421 is text/plain.
   - Bodies over 32 MB get a connection reset from waitress, not a JSON 413.
4. **`--quiet` leaves stderr noisy**: the "Loading checkpoint shards" progress bars still appear.
5. **v1 CLI JSON has no `preprocessing` key**, which the README lists in "the result (… and the CLI's `--json`)".
6. **HTTP `models.handwriting` is the server's absolute checkpoint path** (`/home/user/OCR-Scanner/src/ocr_scanner/weights/checkpoints/handwriting_v1`). This is a minor information disclosure.

### Failure patterns

1. **Orientation classifier on single text lines.** It turns tightly cropped single lines, both handwritten and printed, with high confidence:
   - 8 of 30 IAM line crops;
   - 52 of 84 dose-line crops;
   - the 400 px "Dose 5 mg" image, the 12000×20 strip, and a blank 12000×600 PNG.

   The flip check rescued 4 cases and caused or kept one wrong one. The result is digit-like garbage, sometimes with confidence ≥ 0.5 (IAM row 873: 0.86).
   The same lines on a page canvas, or with orientation off, read well (IAM CER 0.286 → 0.118 with orientation off).
2. **Detector on short lines with large glyphs** (text height a large share of the image): it splits them into characters ("50 mcg" → `1 5 0 mco`). Placing the line on a larger canvas fixes it.
3. **Unflagged wrong doses.** 15 of 84 dose images had wrong numbers and no `confirm_numbers`, 7 of them with all lines at confidence ≥ 0.5. All were printed-routed garbage from patterns 1 and 2, or printed lines.
4. **Over-flagging** in the other direction: 22 of 39 IAM lines without digits had `confirm_numbers` (the printed reading of routed lines). Phantom handwritten "1" lines (conf 0.3295) appear on near-empty crops.
5. **Handwriting reader "corrects" letters into digits** ("SOO" → "500" in 4 of 5 fonts). On real forms it misread ZIP and date digits (48504 → 48564, 76060 → 76000); all of these lines were flagged.
6. **Robustness.** The pipeline is robust to shadow, inversion, low contrast, JPEG q10 and upscaling. It is fragile to blur r=3, 25 % downscale, salt-and-pepper (word spaces lost), and to small skew without `deskew` (≥ 3° costs 0.13–0.19 CER vs clean on average). Deskew recovered synthetic skew to within 1° in 48 of 48 cases.
7. **Reading order on handwritten photos.** The word order of a line gets mixed up (rawwerks rows 1, 2). Struck-out text is read.

### Timing (under shared load; not comparable to the README's 2–5 s)

- With PyTorch's default 4 threads while two other torch processes ran, IAM lines took **73–98 s each**. With `torch.set_num_threads(2)` they took 11–16 s, and about 3–4 s once the load dropped.
- Simple pages took 3–5 s; FUNSD pages 7–13 s; the mean over the 224 orientation and robustness runs was 7.1 s.
- Model load took 4–34 s, depending on load.

The server's ThreadPoolExecutor worker uses torch's default thread count. On a shared or oversubscribed host, thread contention rather than the model dominates latency.

## 9. Raw result files (`/home/user/testwork/results/`)

| Group | Files |
|---|---|
| Handwriting | `agentD_handwriting.jsonl` (IAM, photos, forms, doses, rules), `agentD_iam.csv`, `agentD_doses.csv` |
| Handwriting variants | `agentD_iam_variants.jsonl` (orientation off, on-page, dose orientation probe), `agentD_doses_orientation.csv`, `agentD_short_lines.jsonl` |
| Orientation and robustness | `agentD_orient_robust.jsonl` (part 1: 178 records, cut short by a machine restart), `agentD_orient_robust_part2.jsonl` (the 46 remaining degradation runs, plus 5 clean reruns identical to part 1), merged `agentD_orient_robust_all.jsonl` (224), `agentD_degradation_summary.csv` |
| Edge cases | `agentD_edge.jsonl` |
| CLI | `agentD_cli.jsonl`, `agentD_cli_part2.jsonl` (outputs in `agentD_cli_out/`) |
| HTTP | `agentD_http.jsonl`, `agentD_http_server.jsonl`, `agentD_serve.log` |
| Logs | `agentD_t*.log` |

Note: the perspective and salt-and-pepper noise for the last 4 pages was drawn from a fresh RNG state in the resumed run (`t2b_resume.py`), so those exact images differ from what a single uninterrupted run would produce.
