# Multi-agent review of ocr_scanner

**Start with `COMPILED_REVIEW_PROMPT.md`.** It is one self-contained prompt for another agent to review: the task instructions, the context, headline results, and all five agent reports verbatim.

| File | Agent | Content |
|---|---|---|
| `agent_A_code_review_core.md` | A | Code review: api, pipeline, common, handwriting, orientation, scriptclf, models, crop |
| `agent_B_code_review_page_io.md` | B | Code review: page/*, scanner, cli, server, packaging, existing tests |
| `agent_C_test_results_printed.md` | C | Existing pytest suite; FUNSD, SROIE, CORD and DocLayNet printed datasets |
| `agent_D_test_results_handwriting_robustness.md` | D | IAM handwriting, doses, orientation, degradations, edge cases, CLI, HTTP |
| `agent_E_test_review_and_faults.md` | E | Validation of the test results; root causes; a prioritised fault list (E-01..E-20) |
| `artifacts/results/` | C, D | Raw per-image results (jsonl/csv) and the pytest output |
| `artifacts/scripts/` | A–E | Evidence and test scripts. Their paths are absolute paths from the original session. |
