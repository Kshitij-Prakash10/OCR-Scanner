# OCR-Scanner reports and final assessment

The December 2026 review supports using revision `36b1711` for general OCR with human review of consequential numbers. Medication transcription still needs manual verification. The evaluation used public documents, handwriting samples and synthetic labels. Real prescriptions remain unevaluated.

## Reports in chronological order

- [Initial code and test audit](initial-audit.md) covers the original package at `ec7ca0d`.
- [Agent A — core pipeline](agent_A_code_review_core.md) and [Agent B — page scanner, I/O and packaging](agent_B_code_review_page_io.md) document the baseline code review.
- [Agent C — printed documents](agent_C_test_results_printed.md) and [Agent D — handwriting and robustness](agent_D_test_results_handwriting_robustness.md) report baseline test results.
- [Agent E — fault analysis](agent_E_test_review_and_faults.md) prioritizes the original findings. The [archived scripts and test results](https://github.com/Kshitij-Prakash10/OCR-Scanner/tree/2f1782bec5391f1b876267a473ebf2193fa3f6fd/review/artifacts) accompany these reports.
- [Integration and remediation report](integration.md) records the seven work packages and their paired evaluation at [36b1711](https://github.com/Kshitij-Prakash10/OCR-Scanner/tree/36b1711). Local scratch paths in historical reports refer to the agents’ evaluation environments.

## Final assessment

On the same 24 synthetic crops, exact numeric readings rose from 3 to 20. Wrong readings without a review flag fell from 12 to 1. The earlier 84-image evaluation used a different sample. Across 20 paired document pages, mean character error rate fell from 0.1696 to 0.1637. The faster rejection of a skewed crop on CORD 035 preserved the correct total in this paired run.

The agents reported 635 editable-install test passes. Their isolated wheel check covered 22 passes and three source-only skips. A separate check of the reviewed reading-order module passed 13 tests. Five previously missed examples now request review, including `50mcq` and `Levothyroxine μg`.

### Open findings

- Only 10 of 25 repeated handwritten numeric sequences were exact. Report omissions, wrong values and missed review flags per drug, quantity and unit on a held-out real-world cohort.
- At the reviewed revision, `numbers_disagree("5 mg", "5 mcg")` returns false. A general handwriting review flag can still fire. Unit-only differences bypass the specific disagreement reason and reader-selection margin. [Comparison logic](https://github.com/Kshitij-Prakash10/OCR-Scanner/blob/36b1711/src/ocr_scanner/common.py#L670)
- Original E-09 concerns unnecessary handwriting warnings caused by discarded printed readings. The integration matrix reuses that ID for unit spellings. The new `discarded_printed_only` reason explains the trigger. A paired false-alert measurement remains outstanding.
- Full wheel test parity, real prescription accuracy and possible overlap with training data remain unverified.
