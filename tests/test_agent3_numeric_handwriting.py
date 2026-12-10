"""Regression tests for WP3 (Agent 3): numeric review policy, joined misread tokens, contextual uppercase
units, competing readings, handwriting decoding settings, and blank/speck phantom rejection."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from ocr_scanner import common


# ---------------------------------------------------------------- F-01..F-03: joined misread tokens & normalization

@pytest.mark.parametrize("token", ["SOOmy", "Z.Smy", "SOmcq", "ZOrng", "lOmI"])
def test_joined_lookalike_quantities_with_misread_units_flag_across_v1_and_v2(token):
    text = f"Metformin {token}"
    assert common.has_misread_number(text) is True
    assert common.has_misread_unit(text) is False

    # v2 printed path respects flag_misread_digits switch
    printed_ln = {"text": text, "script": "printed", "confidence": 0.95, "box": [0, 0, 40, 16]}
    assert common.line_confirm_numbers(printed_ln, script_known=True, flag_misread_digits=True) is True
    assert common.line_confirm_numbers(printed_ln, script_known=True, flag_misread_digits=False) is False

    # v2 routed handwriting path (shown or alternate reading)
    for alt_key in ("handwriting_text", "printed_text"):
        routed_ln = {"text": "take after food", alt_key: text, "script": "handwritten",
                     "confidence": 0.91, "box": [0, 0, 40, 16]}
        assert common.line_confirm_numbers(routed_ln, script_known=True, flag_misread_digits=True) is True
        assert common.line_confirm_numbers(routed_ln, script_known=True, flag_misread_digits=False) is False

    # v1 unknown-script path (CLI / API _line)
    assert common.line_confirm_numbers({"text": text}, script_known=False, flag_misread_digits=True) is True
    assert common.line_confirm_numbers({"text": text}, script_known=False, flag_misread_digits=False) is False
    assert text == f"Metformin {token}"  # working copy only


@pytest.mark.parametrize("suffix", sorted(common._MISREAD_UNITS))
def test_all_nine_misread_unit_suffixes_trigger_joined_and_separated(suffix):
    assert len(common._MISREAD_UNITS) == 9
    assert common.has_misread_unit(f"Dose 50{suffix}") is True
    assert common.has_misread_unit(f"Dose 50 {suffix}") is True
    assert common.has_misread_number(f"Dose SO{suffix}") is True
    assert common.has_misread_number(f"Dose SO {suffix}") is True


@pytest.mark.parametrize("text,expected", [
    ("Levothyroxine 50mcq", True),
    ("Metformin 500my", True),
    ("Atorvastatin 20rng", True),
    ("Lactulose 10mI", True),
    ("Ramipril 2.5mq", True),
    ("Salbutamol 5rnl", True),
    ("Haemoglobin 11.8q/dL", True),
    ("Haemoglobin 11.8q/L", True),
    ("11.8q", False),
    ("Dose 50q", False),
    ("Page 11.8q notes", False),
])
def test_joined_misread_unit_acceptance_and_contextual_q(text, expected):
    assert common.has_misread_unit(text) is expected


@pytest.mark.parametrize("text", [
    "gloomy", "academy", "army", "enemy", "anatomy", "slimy",
    "Blog", "Solo", "Somy", "Bomy", "Ismy", "Osmy", "Sosmy",
    "ID5OOmg", "RX-50mcq", "500my_1", "Since 2019 my blood pressure",
])
def test_words_identifiers_and_years_do_not_trigger_misread_predicates(text):
    assert common.has_misread_number(text) is False
    assert common.has_misread_unit(text) is False


@pytest.mark.parametrize("mu", ["\u00b5g", "\u03bcg"])
def test_micro_and_greek_mu_missing_separated_and_joined_quantities(mu):
    missing = f"Levothyroxine {mu}"
    separated = f"Levothyroxine 50 {mu}"
    joined = f"Levothyroxine 50{mu}"
    misread = f"Levothyroxine SO{mu}"

    assert common.has_number_or_unit(missing) is True
    assert common.number_lost(missing) is True
    assert common.line_confirm_numbers({"text": missing, "script": "printed"}, script_known=True) is True

    assert common.has_number_or_unit(separated) is True
    assert common.number_lost(separated) is False
    assert common.has_number_or_unit(joined) is True
    assert common.number_lost(joined) is False

    assert common.has_misread_number(misread) is True
    assert missing.endswith(mu)  # original string untouched


@pytest.mark.parametrize("dash", ["-", "\u2013", "\u2212", "\u2014"])
def test_unicode_minus_and_em_dash_ranges_are_valid_quantities(dash):
    assert common._is_quantity(f"1{dash}2") is True
    dose = f"Paracetamol 1{dash}2 mg"
    tabs = f"1{dash}2 tabs"
    assert common.has_number_or_unit(dose) is True
    assert common.number_lost(dose) is False
    assert common.units_without_quantity(tabs) == []
    assert common.number_lost(tabs) is False


# ---------------------------------------------------------------- A-05 / E-15: contextual uppercase dose units

@pytest.mark.parametrize("text,lost", [
    ("Heparin IU", True),
    ("METFORMIN MG", True),
    ("VITAMIN D IU", True),
    ("LEVOTHYROXINE MCG", True),
    ("LACTULOSE ML BD", True),
    ("Heparin 5000 IU", False),
    ("METFORMIN 500 MG", False),
    ("VITAMIN D 1000 IU", False),
])
def test_contextual_uppercase_dose_units_detect_missing_and_present_quantities(text, lost):
    assert common.has_number_or_unit(text) is True
    assert common.number_lost(text) is lost
    ln = {"text": text, "script": "printed"}
    assert common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=True) is lost


@pytest.mark.parametrize("control", [
    "Department of Mol Biology",
    "IU Health partner clinic",
    "ML Sample",
    "Initials: A G",
    "Dr L Example",
    "Mehta OD Clinic, Station Road",
    "BD Diagnostics Ltd",
    "TDS Medical Group",
    "Acme IU Health",
])
def test_uppercase_initials_and_clinic_names_stay_unflagged(control):
    assert common.has_number_or_unit(control) is False
    assert common.number_lost(control) is False
    assert common.line_confirm_numbers({"text": control, "script": "printed"},
                                       script_known=True, flag_misread_digits=True) is False


# ---------------------------------------------------------------- E-03: min_number_confidence on printed lines

def test_low_confidence_printed_digit_flags_line_despite_high_mean_confidence():
    words = [
        {"text": "Net", "confidence": 0.98},
        {"text": "Amt", "confidence": 0.96},
        {"text": "GST", "confidence": 0.95},
        {"text": "1910", "confidence": 0.43},
    ]
    ln = {"text": "Net Amt GST 1910", "words": [0, 1, 2, 3], "confidence": 0.83, "script": "printed"}
    assert common.printed_min_number_confidence(ln, words=words) == pytest.approx(0.43)
    reasons = common.line_confirm_reasons(ln, words=words, script_known=True, flag_misread_digits=True)
    assert "low_number_confidence" in reasons
    assert common.line_confirm_numbers(ln, words=words, script_known=True, flag_misread_digits=True) is True
    assert ln["confidence"] == 0.83  # original line mean preserved

    # Never associate printed word confidences with a handwriting reading
    hw_ln = dict(ln, script="handwritten", text="Net Amt GST 29.10", handwriting_text="Net Amt GST 29.10")
    assert common.printed_min_number_confidence(hw_ln, words=words) is None


# ---------------------------------------------------------------- E-05, E-09, E-10: competing readings & phantom "1"

def test_competing_numeric_readings_require_margin_and_preserve_provenance(monkeypatch):
    pytest.importorskip("torch")
    from ocr_scanner import scanner as S

    # Narrow margin (0.5341 vs 0.5027 on SROIE 000): keep printed "193.00"
    assert S.choose_reading("193.00", 0.5027, "195.00", 0.5341) == (False, "")
    # Narrow ',000' prior override (0.604 vs 0.597 on SROIE 104): keep printed "MeB 293582"
    assert S.choose_reading("MeB 293582", 0.597, "MBB 29350,000", 0.604) == (False, "")
    # Decimals preserved: "2.5 mg" != "25 mg"
    assert common.numbers_disagree("Ramipril 2.5 mg", "Ramipril 25 mg") is True
    assert common.numbers_disagree("Ramipril 2.5 mg", "Ramipril 2.5mg") is False
    # Strong handwriting win (+0.29) still selects handwriting
    assert S.choose_reading("BP 13,9/96", 0.62, "BP 139/96", 0.91) == (True, "")

    # Scanner.run surfaces numbers_disagree, confirm_reasons, and both readings
    page = np.full((120, 400, 3), 240, np.uint8)
    page[30:60, 40:260] = 30  # dark stroke band so crop has real ink

    class StubOcr:
        rec = None

        def run(self, image, keep_page=False):
            w = [{"text": "193.00", "confidence": 0.5027, "box": [40, 25, 260, 65], "line": 0}]
            lns = [{"text": "193.00", "words": [0], "box": [40, 25, 260, 65], "confidence": 0.5027}]
            return {"text": "193.00", "lines": lns, "words": w, "page_image": page,
                    "page": {"width": 400, "height": 120, "is_scanner_crop": False},
                    "source": {"width": 400, "height": 120}, "scanner": {"used": False},
                    "models": {"detector": "fake", "recogniser": "fake"}}

    class StubHw:
        name = "fake-trocr"

        def read(self, crops):
            return [("195.00", 0.5341)]

    sc = object.__new__(S.Scanner)
    sc.ocr, sc.hw = StubOcr(), StubHw()
    sc.orient, sc.do_deskew, sc.flip_check, sc.clf, sc.postcorrect = None, False, False, object(), False
    sc.mask_neighbours, sc.flag_misread_digits = False, True
    monkeypatch.setattr(S.scriptclf, "handwritten_prob", lambda clf, crops: np.ones(len(crops), dtype=np.float32))

    res = sc.run(Image.fromarray(page))
    ln = res["lines"][0]
    assert ln["text"] == "193.00" and ln["script"] == "printed"
    assert ln["handwriting_text"] == "195.00" and ln["handwriting_confidence"] == pytest.approx(0.5341)
    assert ln["numbers_disagree"] is True
    assert ln["confirm_numbers"] is True
    assert "numbers_disagree" in ln["confirm_reasons"]


def test_discarded_printed_reading_retains_conservative_flag_with_distinct_reason():
    # IAM prose where only discarded CRNN text had gibberish digits
    iam_ln = {
        "text": "Professor E. G. Turner is inclined to take view that",
        "handwriting_text": "Professor E. G. Turner is inclined to take view that",
        "printed_text": "0K8500 C lumnor is uncungd",
        "script": "handwritten",
    }
    reasons = common.line_confirm_reasons(iam_ln, script_known=True, flag_misread_digits=True)
    assert "discarded_printed_only" in reasons
    assert common.line_confirm_numbers(iam_ln, script_known=True, flag_misread_digits=True) is True

    # Genuine alternate-reading-only date, ZIP, and dose remain flagged even when CRNN confidence was low
    for alt_printed in ("05/12/2026", "90210", "Ramipril 2.5 mg"):
        alt_ln = {
            "text": "illegible note",
            "handwriting_text": "illegible note",
            "printed_text": alt_printed,
            "printed_confidence": 0.38,
            "script": "handwritten",
        }
        assert common.line_confirm_numbers(alt_ln, script_known=True, flag_misread_digits=True) is True


def test_phantom_one_rejected_on_blank_and_speck_crops_while_faint_genuine_one_kept():
    pytest.importorskip("torch")
    from ocr_scanner import scanner as S

    blank = np.full((40, 160, 3), 245, np.uint8)
    speck = blank.copy()
    speck[20:22, 80:82] = 30  # 2x2 dust speck

    faint_one = np.full((40, 30, 3), 240, np.uint8)
    faint_one[8:32, 14:16] = 205  # faint pencil '1' (contrast 35, height 24 px, 48 px area)

    assert S.has_handwriting_ink(blank) is False
    assert S.has_handwriting_ink(speck) is False
    assert S.has_handwriting_ink(faint_one) is True

    use_blank, why_blank = S.choose_reading("", 0.0, "1", 0.3295, blank)
    assert use_blank is False and "ink" in why_blank

    use_speck, why_speck = S.choose_reading("2", 0.2345, "1", 0.3295, speck)
    assert use_speck is False and "ink" in why_speck

    use_faint, why_faint = S.choose_reading("", 0.0, "1", 0.3295, faint_one)
    assert use_faint is True and why_faint == ""


# ---------------------------------------------------------------- E-06: TrOCR decoding settings & tail-loop guard

def test_handwriting_reader_uses_wider_ngram_cap_raw_logits_and_tail_loop_stop():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from ocr_scanner import handwriting as H

    assert H.NO_REPEAT == 8
    criteria = H._make_tail_loop_criteria()
    batch = torch.tensor([
        [0, 10, 11, 12, 13, 10, 11, 12, 13, 14],  # 2 repeats only -> keep generating
        [0, 99, 7, 8, 7, 8, 7, 8, 7, 8],          # 4x contiguous 2-gram tail loop -> mark done
    ])
    done = criteria(batch, torch.zeros((2, 20)))
    assert done.tolist() == [False, True]
