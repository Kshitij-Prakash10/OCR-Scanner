# Agent E – Review of the test results and fault analysis

Reviewer: agent E. Date: 2026-12-08. Repository at `ec7ca0d`; nothing under `src/` or `tests/` was changed.
Inputs: the reports of agents A, B, C and D in `review/`, their raw data in `/home/user/testwork/results/`, and the source.
My scripts and outputs are in `/tmp/claude-0/s/258548303029/scratchpad/agentE/`:

| Script | Purpose |
|---|---|
| `spot_c.py`, `spot_d.py` | recompute agent C's and agent D's reported metrics from the raw jsonl/csv/json files |
| `numconf.py` | word confidence of numeric tokens on printed lines vs. whether the token is in the ground truth |
| `exp_orient.py` | orientation classifier on single-line crops: black vs. white letterbox padding vs. a page canvas |
| `exp_verify_turn.py` | candidate fix: accept a quarter turn only if the recogniser reads the turned image better |
| `exp_bates_phantom.py` | vertical (Bates) numbers read after rotating the crop; handwriting reader on blank crops |
| `exp_timing.py` | clean timing on an idle machine (load average about 1): 4/2/1 torch threads, page scanner on/off |
| `exp_order.py` | line grouping on agent C's raw word boxes: baseline vs. slope-corrected vs. `split_gap` vs. 2-column |
| `exp_repeat.py` | handwriting reader on rendered repeated-dose lines, `no_repeat_ngram_size` 4 vs. 0 |

The machine was idle during my runs (agents A–D had finished), so my timings are not affected by contention.

---

## 1. Summary

- **The reported metrics are supported by the raw data.** Every number I recomputed matched, to rounding: agent C's per-dataset CERs and WERs, 6 single-image CERs, the scanner and routing counts, and the pytest counts. So did agent D's IAM, dose, orientation, skew and degradation tables. I found no fabricated or mis-aggregated number.
- **Two of the testers' conclusions do not hold as stated.**
  - *Threads and speed* is an artefact of the shared machine. On an idle machine, torch's default of 4 threads is the fastest setting: 2.0–6.9 s per page, about 2× faster than 1 thread. This is roughly the README's "2 to 5 s".
  - *IAM CER 0.286 "FAIL" vs the README's 0.055* compares the full `Scanner` with what is most likely a crop-level measurement. The orientation fault behind it is real (E-02).
- **The most severe faults, all able to give a wrong number or a number on the wrong medicine without a flag:**
  1. **E-01:** line grouping (`common.group_lines`) on slightly tilted rows. On cord_test_035 it gives `TOTAL 104,000` (true 54,000) at line confidence 0.995 with no flag. A slope-corrected grouping, tested on the raw boxes, cuts CORD relaxed CER from 0.144 to 0.082 and cord_test_035 from 0.348 to 0.028.
  2. **E-02 and E-04:** the orientation stage turns single-line images (52 of 84 dose crops). On small images, docTR's detector upscales the glyphs and splits them into characters. Together they produced 15 of 84 dose images with wrong numbers and no `confirm_numbers`.
  3. **E-03:** printed lines never get `confirm_numbers`, and the line-mean confidence hides a low-confidence numeric word. Only 25 of 284 doubtful numeric tokens sat on a `low_confidence` line.
- **High-severity faults that are flagged but show a wrong value:**
  - **E-05:** the handwriting reading replaces correct printed numbers. In 9 of the 38 lines where the handwriting reading was chosen, the digits changed (e.g. 193.00 → 195.00).
  - **E-06:** `no_repeat_ngram_size=4`. I confirmed it end to end: the third "2.5 mg" of a repeated line was read as "25 mg" at confidence 0.81.
- **Root causes:** 13 of the failure patterns are traced to code with line numbers. 10 are CONFIRMED by a targeted experiment or by direct data, and 3 are INFERRED.
- **Predicted by the reviewers:** of the 34 review findings, 12 are corroborated by test evidence (including A-06, by my experiment). The test failures behind E-02, E-03, E-04, E-05, E-07, E-09, E-10, E-11 and E-12 were not predicted by any reviewer.

---

## 2. Review of test methodology and data validity

### 2.1 Spot checks against the raw files

| Claim (report) | Recomputed from | Result |
|---|---|---|
| C: v2 relaxed CER FUNSD/SROIE/CORD/DocLayNet 0.123/0.035/0.143/0.335; all real 0.131 / median 0.055 | `agentC_summary.csv` | 0.123 / 0.035 / 0.143 / 0.335; 0.131 / 0.055: **match** |
| C: relaxed CER of cord_test_035 0.348, doclaynet_test_3202 0.684, funsd_test_19 0.394, cord_test_050 0.474, sroie_test_000 0.027 | raw `agentC_raw/v2/*.json` text vs `*.gt.json`, my own normalisation | 0.348 / 0.684 / 0.394 / 0.474 / 0.027: **match** (independent recomputation) |
| C: 45 of 74 crops read twice, 43 thrown away; mean 15.75 s vs 7.45 s | `agentC_results.jsonl` | 45 (43 + 2 used); 15.75 / 7.45: **match** |
| C: 102 lines routed (73/16/8/5), kept 27/7/2/0; confirm 40/12/7/8; low-conf 27/6/10/0 | raw json | **match** |
| C: pytest 464 passed, 1 failed | `pytest_full.txt` | 464 PASSED, 1 FAILED: **match** |
| D: IAM CER 0.2859 (median 0.081), WER 0.4509; 8/30 turned; untouched lines CER 0.0711 | `agentD_iam.csv` | 0.2859 / 0.0811 / 0.4509; qt {0:22, 2:6, 1:1, 3:1}; 0.0711: **match** |
| D: orientation off CER 0.1177; on a page 0.1454 with 1 turned | `agentD_iam_variants.jsonl` | 0.1177; 0.1454, 1 turned: **match** |
| D: dose exact 5/24 printed and 20/60 handwriting fonts; 52/84 turned; 15/84 wrong numbers without confirm, 7 with all lines ≥ 0.5 | `agentD_doses*.csv` | **match** (49 of the 52 false turns are k=3) |
| D: skew ±3/±7/±15° cer_vs_clean and deskew recovery; 11 degradations | `agentD_orient_robust_all.jsonl` (224 records, no duplicates) | every mean **matches** to 3 decimals |
| D: 22 of 39 IAM lines flagged `confirm_numbers`, none of the ground-truth lines holds a digit | `agentD_handwriting.jsonl` | 22/39, GT digits 0: **match** |

### 2.2 Methodological weaknesses

**Samples are small.**
- C: 20/20/20/9 pages per dataset.
- D: 30 IAM lines, 8 pages × 11 degradations with one random draw each, and 13 photos.
- Proportions such as "8/30 IAM lines turned" have wide intervals (95 % CI about 12–46 %).
- The distributions are skewed. CORD relaxed CER has a mean of 0.143 and a median of 0.063, so the means are driven by a few pages, as the worst-10 lists show.
- Use the figures for direction and mechanism, not for ranking against the README.

**Timing was measured under CPU contention, and the thread conclusion is wrong.**
- C and D measured under load averages of 6–14 on 4 CPUs.
- C's thread table changed load between rows, as C notes.
- My clean run (`exp_timing.json`, load average about 1), in seconds, two runs each:

| Image (size) | 4 threads, scanner on / off | 2 threads, on / off | 1 thread, on / off |
|---|---|---|---|
| funsd_test_01 (754×1000) | 6.9, 5.6 / 3.3, 3.1 | 11.1, 11.7 / 5.7, 5.6 | 15.8, 17.3 / 11.3, 8.4 |
| sroie_test_000 (463×894) | 3.6, 3.0 / 3.0, 2.7 | 4.8, 3.7 / 4.3, 5.1 | 7.9, 6.9 / 8.8, 7.0 |
| cord_test_000 (432×648) | 2.9, 2.6 / 2.0, 2.7 | 5.2, 5.3 / 3.5, 3.3 | 6.5, 5.3 / 5.3, 5.2 |
| photo_page (1400×1050) | 4.8, 4.4 / 1.9, 2.2 | 7.0, 7.0 / 5.0, 4.4 | 11.7, 10.1 / 4.9, 5.0 |

  - With the default threads the README's "2 to 5 s per page on 4 cores" roughly holds. Pages where the page scanner reads twice reach about 7 s.
  - C's "4 threads 4–13× slower" and D's "thread contention dominates latency" describe oversubscription on a shared host, not a defect of the defaults. Recommending one thread by default would make a dedicated machine about 2× slower.
  - Model load took 4.9 s (README: about 10 s).

**Ground truth.**
- *SROIE:* the GT is upper case, so only the relaxed metrics mean anything (C says so).
- *CORD:* only `valid_line` text is annotated, so BoW precision is underestimated.
- *DocLayNet:* the GT is the PDF text layer. It contains old OCR, invisible text and LaTeX, and it is in column order, so the strict CER mixes reading order with recognition. C's order-free CER handles this correctly.
- *FUNSD:* line order is rebuilt from boxes, and the GT has junk lines.
- *Rotated pages:* D's cer_vs_clean measures stability against the pipeline's own clean output, not accuracy.

**Possible train/test overlap.**
- The printed recogniser was fine-tuned on FUNSD, SROIE and CORD, and the handwriting model on IAM.
- The testers used the HF test splits, but neither could check that repo-trial used the same splits. The Teklia IAM split may not match repo-trial's.
- The low CERs on clean IAM lines (0.071) and SROIE (0.035) may therefore be optimistic.

**Comparisons with the README are not like for like.**
- C says so for the printed CERs.
- D marks IAM as "FAIL" against 0.055. The README's figure is most likely the handwriting reader on line crops (the repo-trial evaluation), while D ran the full `Scanner`: orientation, detection, routing and line grouping. The fair readings of D's data are:
  - the full pipeline is unsuitable for tight line crops (E-02);
  - on lines it does not turn, CER is 0.071 (n = 29 lines).

**Synthetic and framing-dependent inputs.**
- D's 84 dose images are font renderings with a 40 px margin. Some fonts may be in the training data, as D notes.
- The 15/84 "wrong number, no flag" figure depends strongly on the tight framing. The same crops pasted on a 1200×900 canvas read 6 of 6 exactly.
- Skew was a synthetic rotation. The README warns that deskew hurt real photos, and nobody tested real tilted photos.
- The resumed degradation run (part 2) used a fresh RNG state, so those 4 pages cannot be reproduced exactly.
- The dose set is still a realistic stress test: an app user who photographs or crops one label line produces exactly this input.

**Number-rule checks.** D's "14 of 14 README examples match" tested the string rules only, not rendered images. Agent A's unit-spelling gaps (A-05: IU, MG, μg) were not in that set.

**Invariant checks are solid.** C checked 97 v2 results, D checked 571 results plus every HTTP 200 response, and none violated an invariant. D's clean reruns matched the first run exactly, which supports C's statement that accuracy does not depend on load (inference is deterministic).

**Approach.** Changing `s.orient = None` on a loaded `Scanner` (D) is equivalent to `Scanner(orientation=False)`: `scanner.py:83` and `:95` both test `self.orient is not None`. The variants are valid.

### 2.3 Solid and tentative conclusions

| Solid (paired, consistent, or confirmed by mechanism) | Tentative |
|---|---|
| Invariants and contract hold; no crashes in about 790 runs | Absolute CER levels vs README (different GT and evaluation) |
| Full-page 90/180/270° turns: 24/24 correct, output identical to clean | IAM CER of untouched lines (0.071, n = 29; possible split overlap) |
| Orientation stage harms single-line inputs (paired on/off, same images; E-02 experiments) | "15 of 84 dose images unflagged": depends on synthetic tight framing |
| Two-column pages are read across columns (order-free CER 0.05–0.18 vs ordered 0.60–0.73) | Degradation means (n = 8, one draw) |
| Tilt of 3° or more breaks line grouping (paired, 8 pages; deslant experiment, §3.1) | Runtime and thread conclusions of C and D (contention); superseded by §2.2 |
| The page-scanner double read roughly doubles the runtime (clean timing) | C's peak RSS of 2.34 GB vs README's about 2 GB (the eval process held more than a server does) |
| Handwriting readings replace correct printed digits (direct examples) | Real-world false-positive rate of `confirm_numbers` (IAM is prose) |
| Vertical margin numbers are never read (19/20 FUNSD pages; rotation experiment) | Deskew behaviour on real tilted photos (untested) |
| Phantom "1" from the handwriting reader on blank crops (exact confidence reproduced) | |

---

## 3. Root-cause analysis per failure pattern

### 3.1 Prices on the wrong item, labels separated from values, words of neighbouring lines merged (tilt), including cord_test_035 — CONFIRMED

**Symptom.**
- cord_test_035 (with the scanner crop): `TOTAL 104,000`, `CASH 50,000`. The receipt says TOTAL 54,000 and CASH 104,000. Line confidence is 0.995, with no `low_confidence` and no `confirm_numbers`.
- cord_test_080 and cord_test_095: `TOTAL` / `56.181` and similar label/value pairs come out on separate lines.
- D's skew runs, mean CER vs clean: +3° 0.186, −3° 0.132, ±7° 0.16–0.36, ±15° 0.47–0.54. With deskew: 0.03–0.08.

**Root cause.** `common.py:58-98`, `group_lines`.
- A box joins a line only if its centre lies inside the line's *median* top/bottom band (line 83). The band is recomputed as the median of all boxes already in the line (line 89).
- On rows tilted by about 2–7°, the right-aligned price's centre falls outside the label's band. It then either starts its own line or joins the neighbouring row's band.
- Lines are then ordered by median centre (line 94).
- The pipeline calls it without any slope handling (`pipeline.py:173,212`), and deskew is off by default.

**Experiment (`exp_order.py`).**
- I estimated the median slope between neighbouring word boxes and regrouped on `y − x·tanθ`, using agent C's raw boxes and word texts.
- CORD mean relaxed CER fell from 0.144 to **0.082**:

| Image | Estimated slope | Relaxed CER, baseline → deslanted |
|---|---|---|
| cord_test_035 | −6.8° | 0.348 → **0.028** (all prices on their items) |
| cord_test_080 | −2.9° | 0.477 → 0.116 |
| cord_test_095 | −1.9° | 0.344 → 0.128 |
| cord_test_045 | −2.7° | 0.216 → 0.045 |

- There was no regression elsewhere: FUNSD 0.122 → 0.119, SROIE 0.033 → 0.034, DocLayNet unchanged. The pages that were not tilted have an estimated slope of 0°.

**Related:** A-01 (predicted from synthetic boxes).

### 3.2 Scanner crop accepted although its quad shears the page (cord_test_035) — CONFIRMED (data)

**Root cause.** `pipeline.py:185-199`. The crop is kept when it keeps at least 98 % of the words and its *mean recogniser confidence* is at least 0.02 higher (line 194).
- Recogniser confidence is per word and does not see line geometry.
- For cord_test_035 the quad was `[[58.7,6.2],[845.9,50.9],[810.1,1116.6],[19.2,990.9]]`. Its top edge slopes 3.2° and its bottom edge 9.0°, so the warp leaves rows tilted (estimated −6.8° on the crop's boxes).
- The crop was kept on confidence 0.974 vs 0.918.
- Without the scanner, relaxed CER is 0.028 (C).
- E-01 then mis-pairs the rows.

**Related:** none. B tested the warp geometry, not the accept rule.

### 3.3 Orientation stage turns single lines, strips and blank images — CONFIRMED

**Symptom.**
- 52 of 84 dose crops turned, 49 of them by k=3.
- 8 of 30 IAM lines turned, and 2 of those came out empty.
- The 400 px "Dose 5 mg", the 12000×20 strip and the blank 12000×600 image were all turned.
- Results are garbage digits, sometimes at confidence ≥ 0.5 (IAM row 873: 0.86).

**Root cause (several parts).**

1. `scanner.py:83-87` applies any turn whose softmax is at least `ORIENT_MIN_CONF = 0.6` (`scanner.py:37`). There is no check of input shape or text content. The classifier was fine-tuned on pages.

2. `orientation.py:43-51`, `letterbox`: the image is reduced into a 512² square padded with **black** (`np.zeros`, line 48).
   - A wide line becomes a thin bright strip in a black field: for IAM, a median aspect of 13.7 gives a strip about 37 px high.
   - A blank 3000×300 image is classified k=3 at 0.77 with black padding and k=0 with white padding (`exp_orient.py`).

3. The verification step checks only 180° turns. `orientation.py:127-141`, `flip_margin`, rests on the assumption "the classifier never confuses the 90-degree axis on validation". That holds for pages but not for lines: most single-line errors are k=3.
   - `flip_margin` also uses the *printed* recogniser on handwriting.
   - It produced one wrong 180° turn on an upright IAM line (row 388: classifier k=0, flip → final qt 2).

**Experiments.**

- `exp_orient.py`, false turns at confidence ≥ 0.6:

| Input | Black padding (current) | White padding | Pasted on a page canvas |
|---|---|---|---|
| Dose crops | 52/86 | **12/86** | 41/86 |
| IAM lines | 11/30 | 12/30 | 17/30 |

  - Black padding is the main trigger for the dose crops. For IAM lines the line is simply too thin at 512 px.
  - Raising the threshold does not separate true from false turns. At 0.95, 14 of 52 false dose turns remain, and only 19 of 24 true page turns are kept. True turns had confidence 0.85–1.0.

- `exp_verify_turn.py`, candidate fix: accept a proposed turn k only if the mean recogniser confidence on the 48 largest detected boxes is higher after the turn (the `flip_margin` idea generalised to all k).
  - Dose crops: 34 → **69** of 86 correct.
  - IAM lines: 19 → **25** of 30 correct.
  - Six pages × 4 rotations: 23 of 24 correct.
  - The cost is one extra detect and recognise, and only when the classifier proposes a turn.

**Related:** none in the findings. B's hypotheses mention that a blank 12000×600 image was turned to qt 3.

### 3.4 Short lines with large glyphs split into characters ("50 mcg" → `1 5 0 mco`) — CONFIRMED (trigger), mechanism CONFIRMED

**Root cause.** `models.py:57-61` builds docTR's `detection_predictor` with `preserve_aspect_ratio=True`. Its pre-processor is `Resize(output_size=(1024, 1024), preserve_aspect_ratio=True, symmetric_pad=True)` (checked at run time).
- A 277×134 crop is therefore *upscaled* about 3.7×, so the glyphs fill about 40 % of the detector input.
- The pretrained FAST detector, trained on page-scale text, splits such glyphs into characters.
- `pipeline.run` (`pipeline.py:163-170`) only ever downscales (`MAX_SIDE`) and never pads small inputs.

**Evidence.** D's `agentD_short_lines.jsonl`:
- The same crops pasted on a 1200×900 white canvas read 6 of 6 exactly, with orientation on and off.
- Upscaling them 3× does not help, because the ratio of glyph to image stays the same.

**Related:** none. A's hypothesis 10 covers the opposite case, small text.

### 3.5 Wrong printed numbers without `confirm_numbers` — CONFIRMED (design and data)

**Symptom.**

| Read as (true value) | Word confidence | Line confidence | Flags |
|---|---|---|---|
| `60,300` (80,500) | 0.73 | 0.66 | none |
| `1910` (29.10) | 0.43 | 0.586 | none |
| `933682313` (955682313) | 0.74 | – | none |
| `823` (623) | 0.365 | 0.703 | none |

**Root cause.**
- `common.py:451-455`, `line_confirm_numbers`: a printed line (routed = False, script known) is flagged only for a unit without a number (`number_lost`) or for letters that look like misread digits.
- A misread *digit* (6 for 8, 3 for 5) is never flagged.
- `pipeline.py:49-53`, `line_confidence`, is the *mean* word confidence, so one doubtful numeric word in a confident line does not reach `low_confidence` (`scanner.py:134`).
- This matches the README, which promises only `has_numbers` for printed lines. It is still the largest unflagged risk for doses read from printed labels.

**Data (`numconf.py`, FUNSD + SROIE + CORD, printed lines).**
- Of 1,386 numeric tokens, 284 do not appear in the ground truth. This is an upper bound on misreads: some are tokenisation differences.
- Only 25 of those 284 lie on a `low_confidence` line, and 27 on a `confirm_numbers` line.
- A per-word rule, "numeric word confidence < 0.8", would flag 23 % of numeric tokens and catch 58 % of the mismatches. At < 0.9 it would flag 33 % and catch 71 %.

**Related:** none.

### 3.6 Handwriting reader replaces correct printed numbers — CONFIRMED (data)

**Symptom.** In 9 of the 38 lines where the handwriting reading was chosen in C's v2 data, the digits changed:

| Page | Printed reading (confidence) | Handwriting reading (confidence) |
|---|---|---|
| sroie_test_000 | `193.00` (0.503, correct) | `195.00` (0.534) |
| sroie_test_121 | `31803049` (0.501) | `3180,000` (0.754) |
| sroie_test_104 | `MeB 293582` (0.597) | `MBB 29350,000` (0.604) |
| sroie_test_277 | `31 804007` (0.313) | `31 804 051` (0.760) |
| funsd_test_05 | `@001/008` (0.204) | `3001,0002` (0.537) |

- All of these got `confirm_numbers`, but 6 of them are not `low_confidence`, and the value shown is the wrong one.
- The TrOCR model appends `,000` to digit strings it is unsure of, which looks like a training-data prior.

**Root cause.**
- `scanner.py:171-187`, `choose_reading`, uses the handwriting reading when `handwriting_confidence > printed_confidence` (strict, line 187). These are two uncalibrated scales:
  - TrOCR: geometric mean of token probabilities, computed on the processed scores (`handwriting.py:89-95`);
  - CRNN: mean of word confidences.
- Printed receipt lines in dot-matrix or thermal fonts reach `HW_LINE_SHARE = 0.5` (`scanner.py:38,111-114`; scriptclf). 102 printed-document lines were routed.

**Related:** none.

### 3.7 Repeated doses corrupted by the n-gram ban — CONFIRMED (`exp_repeat.py`)

**Root cause.** `handwriting.py:20,86`, `no_repeat_ngram_size=4`.
- With the ban, 5 of 25 rendered repeated-dose lines were read exactly; without it, 10 of 25.
- NothingYouCouldDo: `2.5 mg / 2.5 mg / 2.5 mg` → `2.5 mg 1 2.5 mg 1 **25 mg**` (confidence 0.813). Without the ban: `2.5 mg 1 2.5 mg 1 2.5 mg` (0.837).
- In 4 of 5 fonts, the third `10 mg` became `10mg` at confidence 0.90–0.94. Without the ban it was read exactly at 0.96–0.99.
- The confidence barely drops, because it is normalised over the *processed* scores (`handwriting.py:89-90`).

**Related:** A-06 (predicted at tokenizer level; now confirmed end to end).

### 3.8 `confirm_numbers` false positives on handwriting without digits — CONFIRMED (data)

**Symptom.** 22 of 39 IAM output lines were flagged, although no ground-truth line holds a digit. On the 22 lines that were not turned, 15 of 29 lines were flagged.

**Root cause.** `common.py:447-452`: for a routed line, *any* of `text`, `handwriting_text` and `printed_text` holding a number flags it.
- For 13 of the 15, only the discarded `printed_text` held digits. The CRNN reads handwritten o, a and e as `0`, e.g. `0K8500 C lumnor …` and `inyhow Homer 00eS …` (`agentD_handwriting.jsonl`).
- This follows the documented rule ("either reader can be the one that kept the digits"). In practice the flag fires on about half of all handwritten lines, which erodes the safety signal (alarm fatigue).

**Related:** none.

### 3.9 Phantom "1" lines — CONFIRMED (`exp_bates_phantom.py`)

**Root cause.**
- The handwriting reader returns `('1', 0.32947)` for blank white crops of any size and grey level, and `'1'` (0.41) for a thin dash. This reproduces exactly the 0.3295 that D and C saw (funsd_test_03, the 400 px text, coloured text).
- `scanner.py:184-186`: when the printed reading is empty, the handwriting reading is used *whatever its confidence*.
- In funsd_test_03 the phantom also beat a printed `2` (0.2345 vs 0.3295).
- Specks become routed lines because `scriptclf` scores tiny crops as handwriting.
- These lines are `low_confidence` and `confirm_numbers`, so they are visible, but a stray "1" on a dose page is dangerous.

**Related:** none.

### 3.10 Vertical margin text dropped (FUNSD Bates numbers, 19/20 pages) — CONFIRMED

**Root cause.**
- `pipeline.py:151-153`, `recognise`: axis-aligned crops go to the CRNN as they are, and there is no orientation handling for crops that are taller than wide.
- The result is `''`, `'1'` or `':'`. `drop_empty_lines` then removes the line.

**Experiment.**
- 12 tall boxes (height > 2.5 × width) on 20 FUNSD pages.
- Rotated 90° counter-clockwise, the crops read `82251504`, `82254765`, `82491256` at confidence 0.98–0.99. 5 of 12 were exact; in the others the detector had split the number into two boxes.
- Medicine packs often print the batch and expiry vertically, so this matters in this domain.

**Related:** none.

### 3.11 Merged words (`CITYCLINIC`, `PARACETAMOL.500`, `SMG`) — CONFIRMED (mechanism)

**Root cause.**
- The detector returns one box for two words (on the bundled receipt, `CITYCLINIC` is one 240 px box).
- The recogniser's 126-character vocabulary has **no space** (checked on `crnn_mobilenet_v3_large`), so a multi-word box can never be read with a space.
- Between `PARACETAMOL` and `500` the recogniser inserted `.`.
- Salt-and-pepper noise bridges the gaps (`5 MG` → `SMG`, with the digit lost and no flag).
- The code (`pipeline.py:143-153`) never splits boxes.

**Related:** A-08 is related (empty words producing double spaces).

### 3.12 Two-column pages read across the columns — CONFIRMED (code and data)

**Root cause.**
- `group_lines` (`common.py:58-98`) bands the whole page width, with no column or gutter analysis.
- `split_gap` exists (`common.py:96-97`) but is off (`pipeline.py:173,212`). It would not help anyway: its segments stay adjacent. In `exp_order.py` it changed CER by 0.000.
- A crude two-column re-order fixed doclaynet_test_4002 (0.732 → 0.187) but hurt others (mean 0.335 → 0.504). A real layout step (XY-cut) is needed.

**Related:** A-01 shares the code; the README says "no layout analysis".

### 3.13 Wasted double reads (performance) — CONFIRMED

**Root cause.**
- `pipeline.py:185-199`: whenever the page is found and passes `scanner_decision`, the warped crop is fully detected and recognised again. In 43 of 74 runs it was then discarded.
- `scanner.py:98-104`: a 180° flip re-runs the whole `ocr.run`, including the page-scanner stage (doclaynet_test_2001: 33.9 s, the slowest page).
- Clean cost at 4 threads: funsd_test_01 6.3 vs 3.2 s; photo_page 4.6 vs 2.1 s.

**Related:** A-13 (a different preprocessing cost).

### 3.14 Coordinates in the downscaled or turned frame — CONFIRMED (reviewers); corroborated by D and C

- `pipeline.py:27,165-172,209`: boxes are in the working frame of at most 2400 px. D saw 4524×6000 → `page` 1809×2400, and a 7000² upload → 2400².
- `scanner.py:83-91`: corners and `source_quad` are in the turned frame.
- C's check that `source_quad` lies inside the *turned* input passed, which is consistent with A-04.

**Related:** A-03, A-04, B-01, B-03.

### 3.15 Smaller patterns

**Empty words inside v2 lines (double spaces); empty lines in v1.** C: 14 empty words, 8 of them inside lines; 3 v1 results with an empty line. Cause: `pipeline.py:215` joins empty texts, and v1 has no `drop_empty_lines`. A-08. CONFIRMED.

**`preprocessing` keys.** `flip_check` is missing with orientation off (D's `orientation_off` records), and the v1 CLI JSON has no `preprocessing`. A-16. CONFIRMED.

**CLI, HTTP and logging.**
- `--quiet` still shows a progress bar (B-12).
- The Host 421 answer is `text/plain` (B-13).
- Bodies over 32 MB get a connection reset from waitress, not a JSON 413 (new, low): `server.py` `waitress_options()` keeps waitress's default `max_request_body_size`.
- Two concurrent requests both get 200 by design (`api.py:85`, `MAX_WAITING=3`). The README's "503 when busy" understates the queue (doc, low).
- The HTTP response holds the absolute checkpoint path (A-09).
- A directory argument is reported as "no such file" (B-11, wording).

**Test-suite failure.** `tests/test_end_to_end.py:169` fails, rather than skips, under an editable install: it only skips when the import fails (new, low; test code).

**Thread count.** The package never sets torch threads (`grep set_num_threads src/` finds nothing). Under oversubscription this is 4–13× slower (C), but at idle the default is the fastest (§2.2). This is a deployment note, not a code fault. INFERRED as only a doc/config issue.

**Degradation fragility** (blur r=3, 25 % downscale). This is model capacity: there is no specific code fault. The downscale case partly overlaps the detector scale issue in E-04 (INFERRED).

---

## 4. Cross-reference matrix

Status: **Corroborated** = test data shows the predicted effect; **Confirmed (E)** = shown by my experiment; **Reviewer only** = confirmed by the reviewer's own script, not exercised by C/D; **Untested**; **Doc** = a documentation-only finding.

| Finding | Test evidence | Status | E-fault |
|---|---|---|---|
| A-01 group_lines on tilt | D skew (3° → 0.13–0.19 CER vs clean); C CORD label/price splits; E deslant experiment (CORD 0.144 → 0.082) | **Corroborated, Confirmed (E)** | E-01 |
| A-02 small box sorted first | none (no superscripts or quotes tested) | Reviewer only | E-17 |
| A-03 boxes in the ≤2400 px frame | D: 4524×6000 → page 1809×2400; HTTP 7000² → 2400² | **Corroborated** | E-14 |
| A-04 corners in the turned frame | C: `source_quad` within the *turned* input on turned_page (consistent) | Weakly corroborated | E-14 |
| A-05 IU/MG/μg not units | not tested (D's rule set lacked these spellings) | Reviewer only | E-15 |
| A-06 no_repeat_ngram | E: `2.5 mg` → `25 mg` (0.81); exact 5/25 → 10/25 without the ban | **Confirmed (E)** | E-06 |
| A-07 silent fallback download | none | Reviewer only | E-16 |
| A-08 empty words kept | C: 3 v1 empty lines; 8 empty words inside v2 lines → double spaces | **Corroborated** | E-19 |
| A-09 absolute path in `models` | D: HTTP `models.handwriting` path | **Corroborated** | E-20 |
| A-10 no KV cache | not measured by C/D | Reviewer only (perf) | E-18 |
| A-11 v1 `script: printed` | none | Reviewer only | E-20 |
| A-12 0×0 crash | D: 1×1, 15×15, 16×16 OK; 0×0 not tested | Untested | E-20 |
| A-13 full-res preprocessing | D: upscale to 6000 px ran fine; memory not measured | Untested | E-18 |
| A-14 catch_warnings race | none | Untested | E-20 |
| A-15 weights_only default | none | Doc | E-20 |
| A-16 `preprocessing` keys | D: no `flip_check` with orientation off; v1 CLI has no `preprocessing` | **Corroborated** | E-19 |
| B-01 boxes in the downscaled frame | as A-03 | **Corroborated** | E-14 |
| B-02 Python ≥3.12 needed | none (testers used 3.13) | Reviewer only | E-16 |
| B-03 corners in the turned frame | as A-04 | Weakly corroborated | E-14 |
| B-04 sdist leaves out tests/data | none | Reviewer only | E-20 |
| B-05 NaN/inf → black | none | Reviewer only | E-20 |
| B-06 12-bit in I;16 → black | D: I;16 PNG over HTTP read fine (full-range data) | Untested for 12-bit | E-20 |
| B-07 `La` mode raises | D tested LA, not La | Untested | E-20 |
| B-08 poly_mask off by one | none (no measurable effect expected) | Reviewer only | – |
| B-09 scale truncation | none | Reviewer only | – |
| B-10 fallback image size | none | Reviewer only | – |
| B-11 CLI errors after the run | D: directory → "no such file" (wording); output-path case not tested | Partly corroborated | E-20 |
| B-12 `--quiet` progress bar | D CLI: progress bars on stderr | **Corroborated** | E-20 |
| B-13 421 text/plain | D HTTP: 421 text/plain | **Corroborated** | E-20 |
| B-14 README size limits incomplete | D HTTP: 56 MP JPEG → 400; 12001×601 → "too many pixels"; 12000×20 → "too narrow" | **Corroborated** | E-20 |
| B-15 pickle model_root | none | Reviewer only | E-20 |
| B-16 FEATURE_NAMES race | none | Untested | E-20 |
| B-17, B-18 manifest and wheel size | none | Reviewer only | – |
| B hypothesis: blank 12000×600 turned | D edge cases; E: blank 3000×300 → k=3 at 0.77 with black padding | **Confirmed (E)** | E-02 |

**Test failures that no reviewer predicted (new faults):**

| Fault | Failure |
|---|---|
| E-02 | orientation on lines |
| E-03 | unflagged printed digits |
| E-04 | detector upscaling |
| E-05 | handwriting override of printed digits |
| E-07 | scanner crop accept rule |
| E-08 | two-column order: a test finding; README limit, but it contradicts "reading order" |
| E-09 | `confirm_numbers` false positives |
| E-10 | phantom "1" |
| E-11 | vertical text |
| E-12 | merged words |
| E-13 | double reads |
| E-20 | 32 MB connection reset; editable-install test failure |

---

## 5. Prioritised fault list

Severity weighs user impact for a health diary. Silently wrong numbers, or a number attached to the wrong medicine, come first.

### E-01 — critical — Line grouping on tilted rows attaches values to the wrong item

- **Symptom:** cord_test_035 `TOTAL 104,000` (true 54,000), `CASH 50,000` (true 104,000), line confidence 0.995, no flag. Label/value splits on cord_test_080, 095 and 045. Skew of ±3° costs 0.13–0.19 CER vs clean (n = 8 pages), up to 0.60.
- **Root cause:** `common.py:58-98` (band test line 83, median band line 89). The pipeline calls it at `pipeline.py:173,212` with no slope handling; deskew is off by default. **CONFIRMED.**
- **Related:** A-01.
- **Fix:** estimate the dominant baseline slope from neighbouring word pairs (median of slopes between pairs with vertical overlap ≥ 0.3) and group on `y − x·tanθ`. Better still, chain words to their nearest right-hand neighbour with a local, not global, band. The global-slope version, tested on the raw boxes: CORD 0.144 → 0.082, cord_test_035 0.348 → 0.028, no regression on FUNSD, SROIE or DocLayNet.
- **Tests:**
  - a synthetic receipt with item/price rows at ±2°, ±4° and ±6°, asserting each price is on its item's line;
  - a regression fixture from cord_test_035's word boxes asserting `TOTAL` shares a line with `54,000`.

### E-02 — critical — Orientation stage turns single-line, strip and blank images, giving garbage digits

- **Symptom:** 52 of 84 dose crops and 8 of 30 IAM lines turned. IAM CER 0.286, or 0.118 with orientation off. Dose crops exact 25 vs 52 of 84 with orientation off. 15 of 84 dose images had wrong numbers with no `confirm_numbers`, 7 of them with every line at confidence ≥ 0.5 (e.g. "0.5 mg" → `5 C` at 0.97 / 0.60).
- **Root cause:**
  - `scanner.py:83-87` with `ORIENT_MIN_CONF=0.6` (`:37`): no guard on shape or content;
  - `orientation.py:43-51`: black letterbox padding (line 48);
  - `orientation.py:127-141`: verification for k=2 only, assuming the 90° axis is never confused, with the printed recogniser used on handwriting (wrong 180° turn on IAM row 388).
  - **CONFIRMED.**
- **Related:** none; B's hypothesis on blank strips.
- **Fix:**
  1. Pad the letterbox with the paper colour (border median), not black. Dose false turns 52 → 12.
  2. Verify every proposed k ≠ 0 by comparing recogniser confidence on the largest detected boxes before and after the turn. Dose 34 → 69 of 86 correct, IAM 19 → 25 of 30, pages 23 of 24.
  3. Do not turn when the input's aspect ratio exceeds about 4:1 or fewer than about 3 words are detected, unless the verification agrees.
- **Tests:**
  - rendered single-line labels ("Metformin 500 mg", "0.5 mg", "Vitamin D 1000 IU") in 2 printed and 2 handwriting fonts with a 40 px margin, asserting `quarter_turns == 0` and the digits are exact;
  - blank and strip images asserting `quarter_turns == 0`.

### E-03 — critical — Misread digits on printed lines are never flagged, and the line mean hides them

- **Symptom:**

| Read as (true value) | Word confidence | Line confidence | Flags |
|---|---|---|---|
| `60,300` (80,500) | 0.73 | – | none |
| `1910` (29.10) | 0.43 | 0.59 | none |
| `823` (623) | 0.37 | 0.70 | none |

  Only 25 of 284 doubtful numeric tokens were on `low_confidence` lines.
- **Root cause:**
  - `common.py:451-455`: printed lines are flagged only by `number_lost` or the misread-letter checks;
  - `pipeline.py:49-53`: the line confidence is a mean;
  - `scanner.py:134`: `low_confidence` is a line threshold.
  - Documented behaviour, but unsafe for doses. **CONFIRMED.**
- **Related:** none.
- **Fix:**
  - set `confirm_numbers` (or a new `check_digits`) on a printed line when any word holding a digit has confidence below about 0.85. Choose the threshold on validation; rough data: < 0.8 flags 23 % of numeric words and catches 58 % of mismatches;
  - expose `min_number_confidence` per line;
  - state the residual risk in the README.
- **Test:** a unit test of `line_confirm_numbers` with a word list `[("Total", 0.99), ("1910", 0.43)]` expecting a flag, plus a fixture from sroie_test_242.

### E-04 — high — Small images are upscaled by the detector, so large glyphs split into characters

- **Symptom:** "50 mcg" → `1 5 0 mco`; "0.5 mg" → `-\n0 mo` with orientation off; 400 px "Dose 5 mg" → 7 lines of garbage. The same crops on a 1200×900 canvas read 6 of 6 exactly.
- **Root cause:**
  - `models.py:57-61`: docTR's `Resize((1024,1024), preserve_aspect_ratio=True)` upscales small inputs;
  - `pipeline.py:163-170`: the pipeline only downscales and never pads.
  - Trigger **CONFIRMED** (D's canvas probe); mechanism **CONFIRMED** (pre-processor inspected).
- **Related:** none.
- **Fix:** before detection, pad inputs whose long side is under about 1024 px onto a paper-coloured canvas of 1024 px (scale 1), or cap the detector's upscale factor. Map the boxes back by subtracting the offset.
- **Test:** the same rendered labels as in E-02, with orientation off, asserting exact text, so that this fault is caught separately from E-02.

### E-05 — high — The handwriting reading replaces correct printed numbers

- **Symptom:** 9 of 38 hand-chosen lines on printed documents changed digits:
  - sroie_test_000 `193.00` → `195.00` (0.503 vs 0.534);
  - `31803049` → `3180,000`;
  - `293582` → `29350,000`.
  
  All have `confirm_numbers`, but 6 are not `low_confidence`, and the shown value is wrong.
- **Root cause:**
  - `scanner.py:171-187`: strict `>` between uncalibrated confidences (line 187);
  - `scanner.py:38,111-114`: printed receipt fonts reach a share of 0.5;
  - `handwriting.py:89-95`: the confidence is computed on the processed scores.
  - **CONFIRMED.**
- **Related:** none.
- **Fix:** keep the printed reading unless the handwriting confidence exceeds it by a margin (e.g. 0.15), or the line's handwritten share is at least 0.8, *especially* when the two digit strings differ. When they differ, always return both readings and mark the line `digits_disagree`. Calibrate both confidences on validation.
- **Test:** unit test `choose_reading("193.00", 0.5027, "195.00", 0.5341)` → keep printed; an end-to-end SROIE fixture line.

### E-06 — high — The n-gram ban corrupts repeated doses

- **Symptom:** `2.5 mg / 2.5 mg / 2.5 mg` → third dose read as `25 mg` (confidence 0.81); 4 of 5 fonts read `10 mg 10 mg 10mg`. Exact 5/25 with the ban vs 10/25 without.
- **Root cause:** `handwriting.py:20,86` (`no_repeat_ngram_size=4`); the confidence comes from the processed scores (`:89-90`). **CONFIRMED.**
- **Related:** A-06.
- **Fix:** remove the ban, or raise it to 8 or more, or use a loop guard (stop when the last k tokens repeat 3 times). Compute the confidence from the raw logits (`output_logits=True`).
- **Test:** rendered repeated-dose lines in 5 handwriting fonts, asserting the digit sequences are exact.

### E-07 — high — Scanner crop accepted on mean confidence although its quad shears the rows

- **Symptom:** cord_test_035 (see E-01). The crop was kept on 0.974 vs 0.918. The quad edges slope 3.2° and 9.0°. Without the crop, CER is 0.028.
- **Root cause:** `pipeline.py:185-199` (accept rule, line 194). **CONFIRMED.**
- **Related:** none (B checked the geometry only).
- **Fix:**
  - also require that the warp does not worsen the line structure, e.g. the median word-pair slope on the crop is within ±1° and the number of lines is not larger than on the whole photo;
  - or reject quads whose opposite edges differ in angle by more than about 4°;
  - E-01's fix also absorbs most of the damage.
- **Test:** a cord_test_035 regression asserting `TOTAL` is on the same line as `54,000`, scanner on.

### E-08 — medium — Two-column pages are read across the columns

- **Symptom:** DocLayNet two-column pages: ordered CER 0.60–0.73 vs order-free 0.05–0.18.
- **Root cause:** `common.py:58-98` (no column analysis); `split_gap` is off and does not reorder. **CONFIRMED.**
- **Related:** A-01 (same function).
- **Fix:** add gutter detection or XY-cut before line grouping. At least state in the README that `text` is not in reading order on multi-column pages.
- **Test:** a synthetic two-column page with distinct words per column, asserting all left-column lines come before the right column.

### E-09 — medium — `confirm_numbers` fires on half of all handwritten lines with no digits

- **Symptom:** IAM: 15 of 29 upright lines flagged with no digits in the ground truth; 13 of them only because of the discarded printed reading (`0K8500 C lumnor …`).
- **Root cause:** `common.py:447-452` (any reading counts). **CONFIRMED.**
- **Related:** none.
- **Fix:** count the discarded printed reading only when its digit tokens are whole numeric tokens (e.g. `^\d[\d.,/-]*$`) with word confidence ≥ 0.5. Keep counting the shown and handwriting readings. Measure the miss rate on D's form-field set, where 10/10 must stay flagged.
- **Test:** IAM-style lines with no digits must not be flagged; handwritten form dates and ZIPs must stay flagged.

### E-10 — medium — Phantom "1" lines from the handwriting reader on near-empty crops

- **Symptom:** a handwritten `1` at confidence 0.3295 on specks and blank areas (funsd_test_03, the 400 px text, coloured text). It also beat a printed `2` in funsd_test_03.
- **Root cause:**
  - TrOCR returns `('1', 0.32947)` for any blank crop (reproduced);
  - `scanner.py:184-186` uses the handwriting reading whatever its confidence when the printed reading is empty;
  - specks are routed by `scriptclf`.
  - **CONFIRMED.**
- **Related:** none.
- **Fix:**
  - when the printed reading is empty, require a handwriting confidence of at least 0.5;
  - do not route boxes smaller than about 0.5 × the median word height, or with an ink share under 2 %;
  - reject handwriting readings that are a single character with confidence < 0.5.
- **Test:** a page with a speck and a blank margin box must produce no line.

### E-11 — medium — Vertical text is never read

- **Symptom:** FUNSD vertical Bates number missing on 19 of 20 pages. Medicine boxes commonly print the batch and expiry vertically.
- **Root cause:** `pipeline.py:151-153` (no rotation of tall crops; docTR's crop-orientation step is not used); `scanner.py:137` then drops the empty line. **CONFIRMED.** Rotated crops read the number at 0.98–0.99.
- **Related:** none.
- **Fix:** for crops with height > 1.5 × width, also read them rotated by ±90° and keep the most confident reading (or enable docTR's crop orientation model). Mark such lines `rotated: true`.
- **Test:** a rendered page with a vertical "LOT 12345 EXP 03/27" on the margin, asserting that it is in `text`.

### E-12 — medium — Merged words; doses glued to names

- **Symptom:**
  - `CITYCLINIC PHARMACY` and `PARACETAMOL.500 MG` on the clean bundled receipt;
  - FUNSD has 149 merges per 3,393 words;
  - under salt-and-pepper noise, `5 MG` → `SMG`, with the digit lost and no flag (and `MG` in capitals does not count as a unit either; see E-15).
- **Root cause:** the detector merges word boxes, and the recogniser vocabulary has no space (126 characters, checked); `pipeline.py:143-153` never splits boxes. **CONFIRMED** (mechanism).
- **Related:** A-08 (related).
- **Fix:** split boxes at internal whitespace (column projection of the binarised crop, gap > 0.5 × height) before recognition. Optionally, let the number rules split `NAME.500` and `500MG` tokens (`_JOINED_DOSE` already exists for the latter).
- **Test:** the bundled receipt must read `PARACETAMOL 500 MG`, and `has_numbers` and the unit logic must see `500` and `MG` as separate tokens.

### E-13 — medium (performance) — The page scanner and the flip check re-read the whole page

- **Symptom:** 43 of 74 runs read the crop in full and then discarded it. Clean timings, 4 threads: funsd_test_01 6.3 vs 3.2 s; photo_page 4.6 vs 2.1 s. The flip re-read on doclaynet_test_2001 took 33.9 s (under load).
- **Root cause:** `pipeline.py:185-199`; `scanner.py:98-104` (a full `ocr.run` including the scanner). **CONFIRMED.**
- **Related:** A-13 (different).
- **Fix:**
  - decide on the crop from geometry plus a sample of about 32 words recognised on both, and fully read only the image that is kept;
  - on a flip, reuse the scanner decision and rotate the boxes instead of re-detecting;
  - run the flip check on the first-pass boxes *before* the page-scanner stage.
- **Test:** with stub models, count detector calls: at most 2 per page in the worst case, and 1 when no crop is kept.

### E-14 — medium — Boxes, corners and `source_quad` are not in input pixels

- **Symptom:** a 4524×6000 input gave `page` 1809×2400; HTTP 7000² gave 2400². Corners are in the turned frame.
- **Root cause:** `pipeline.py:27,165-172,209`; `scanner.py:83-91`. **CONFIRMED** (by the reviewers and corroborated by D).
- **Related:** A-03, A-04, B-01, B-03.
- **Fix:** as A and B propose: map `box` back by 1/s and through the inverse turn, or document the frame and return `source` and a scale in the API.
- **Test:** a 4032×3024 photo, checking that the boxes overlay the input; and a 90°-turned photo, checking that the corners are inside the input bounds.

### E-15 — medium — Dose units in capitals, IU and μg are not recognised

- **Symptom:** handwritten "Heparin IU" and "METFORMIN MG" get no `confirm_numbers` (A's string tests). No end-to-end test evidence.
- **Root cause:** `common.py:130-137`. Reviewer-CONFIRMED.
- **Related:** A-05.
- **Fix and test:** as A proposes (add `IU`, normalise with NFKC, accept all-caps units on all-caps lines); add rendered label images.

### E-16 — medium — Silent download of weights that were not fine-tuned; wrong Python floor

- **Root cause:** `orientation.py:37`, `handwriting.py:55-67`; `pyproject.toml:10`. Reviewer-CONFIRMED; not tested.
- **Related:** A-07, B-02.
- **Fix and test:** as A and B propose (raise when a checkpoint is missing; set `requires-python >= 3.12`).

### E-17 — low — A superscript or an opening quote becomes a line before its own line

- **Root cause:** `common.py:78-93`. Reviewer-CONFIRMED; not tested.
- **Related:** A-02.
- **Fix:** as A proposes. It would also come out of the E-01 redesign.

### E-18 — low (performance) — No KV cache; full-resolution preprocessing; thread count

- **A-10 and A-13:** not measured by C or D.
- **Thread count:** the package never sets torch threads. The default is correct on an idle host; under oversubscription it is 4–13× slower. Document `OMP_NUM_THREADS` and `torch.set_num_threads` for shared hosts, and optionally add `--threads` to the CLI and server. The finding is INFERRED to be a deployment note only.
- **Test:** none needed beyond a documented benchmark.

### E-19 — low — v1/v2 inconsistencies: empty lines and words, `preprocessing` keys

- **Symptom:** 3 v1 results with empty lines; 8 empty words inside v2 lines (double spaces); `flip_check` missing with orientation off; no `preprocessing` in v1 CLI output.
- **Root cause:** `pipeline.py:203-217`; `scanner.py:95-97`; `cli.py` (v1 path). **CONFIRMED.**
- **Related:** A-08, A-16.
- **Fix:** skip empty words when joining; apply `drop_empty_lines` in v1; always emit the `preprocessing` keys.

### E-20 — low — Interface, packaging and security notes

- **Corroborated by tests:** B-12 (`--quiet`), B-13 (421 plain text), B-14 (README limits), A-09 (absolute path in `models`), B-11 (directory wording).
- **New:**
  - bodies over 32 MB get a connection reset from waitress instead of a JSON 413 (`server.py`, `waitress_options`);
  - the README's "503 when busy" does not mention that up to 3 requests are held for up to 60 s (`api.py:85`);
  - `tests/test_end_to_end.py:169` fails, rather than skips, under an editable install.
- **Reviewer only, untested:** A-11, A-12, A-14, A-15, B-04 to B-07, B-15, B-16.

---

## 6. Open questions and tests still needed

1. **Real medicine material.**
   - No tester used real medicine boxes, prescriptions or discharge letters.
   - The most important missing test: 50 or more real photos of labels and handwritten prescriptions with transcribed doses.
   - Report, per number: read exactly / wrong but flagged / **wrong and unflagged**.
   - E-01 to E-07 predict where the unflagged errors will come from.
2. **Real tilted photos.** Real photos at 1–5° tilt with deskew on and off, to settle the README's warning against D's synthetic result (deskew recovers 48 of 48). E-01's slope-aware grouping may make deskew unnecessary.
3. **Validate the fixes for E-02 and E-04 on full pages.** The turn verification was checked on 24 page rotations. It needs the 2,732-turn validation set and GNHK pages to check that it does not cost real-page accuracy. It also adds a detect and recognise pass when the classifier proposes a turn. Measure the time.
4. **`confirm_numbers` precision and recall on real handwriting with digits.** IAM is prose, and D's form set has 10 rows. GNHK, or a handwritten dose set, should measure both the miss rate (E-06, E-05) and the false-positive rate (E-09) before E-09's fix ships.
5. **A threshold for E-03.** My numeric-token analysis matches tokens to the GT approximately: tokenisation differences inflate the "wrong" count. Build an exact per-number benchmark on SROIE and CORD totals and dates, then pick the threshold.
6. **Train/test split overlap** for the IAM, FUNSD, SROIE and CORD test rows used here vs repo-trial's training splits. This is unknown, and it affects how optimistic the CERs are.
7. **Untested review findings that still matter:**
   - A-05 units end to end;
   - A-07 with the network blocked;
   - A-02 superscripts ("10 mg/m²");
   - B-06 12-bit grey scans;
   - A-13 memory on 48 MP photos;
   - B-02 install on Python 3.10/3.11;
   - B-04 sdist tests.
8. **Memory.** C saw a peak RSS of 2.34 GB in the evaluation process. Measure the server's RSS over 50 sequential v2 requests against the README's "about 1.5 GB, up to about 2 GB".
9. **Why TrOCR appends `,000`.** Check whether the fine-tuning data (synthetic doses) has a prior towards `,000` and round numbers. This affects E-05 and every handwritten number.
