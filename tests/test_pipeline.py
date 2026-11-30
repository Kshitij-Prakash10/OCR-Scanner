"""Unit tests for the printed pipeline and the shared rules (reading order, numbers and units), plus the
bundled weights loading without docTR's cache."""
from __future__ import annotations

import os

import numpy as np
import pytest

from ocr_scanner import common




# ---------------------------------------------------------------- reading order

def test_group_lines_orders_top_to_bottom_left_to_right():
    boxes = np.array([[60, 52, 100, 62],   # line 2, right
                      [10, 10, 50, 20],    # line 1, left
                      [10, 50, 50, 60],    # line 2, left
                      [60, 11, 100, 21]],  # line 1, right (1 px lower than its neighbour)
                     float)
    assert common.group_lines(boxes) == [[1, 3], [2, 0]]
    assert common.page_text(["d", "a", "c", "b"], boxes) == "a b\nc d"


def test_group_lines_keeps_a_small_word_on_its_line_and_handles_empty():
    boxes = np.array([[0, 0, 40, 20], [50, 12, 55, 18], [0, 30, 40, 50]], float)  # a comma-sized box
    assert common.group_lines(boxes) == [[0, 1], [2]]
    assert common.group_lines(np.zeros((0, 4))) == [] and common.page_text([], np.zeros((0, 4))) == ""


def test_split_segments_at_wide_gaps():
    boxes = np.array([[0, 0, 30, 10], [34, 0, 60, 10], [200, 0, 230, 10]], float)
    assert common.split_segments([0, 1, 2], boxes) == [[0, 1], [2]]
    assert common.union(boxes[:2]) == [0, 0, 60, 10]


def test_group_lines_with_many_small_boxes_between_two_words_of_a_line():
    """Eight dot-sized boxes (punctuation, specks) sit between two words of one line and come between
    them in top-to-bottom order; the second word must still join the first word's line."""
    words = [[0, 100, 40, 110], [300, 101, 340, 111]]
    small = [[60 + 30 * k, 103, 64 + 30 * k, 108] for k in range(8)]
    other = [[0, 130, 40, 140]]  # the next line
    boxes = np.array(words + small + other, float)
    lines = common.group_lines(boxes)
    assert lines == [[0, 2, 3, 4, 5, 6, 7, 8, 9, 1], [10]]


def _group_lines_reference(boxes):
    """The rule of group_lines written plainly, comparing every earlier line (no lookback limit)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    lines, ext = [], []
    for i in np.argsort(cy, kind="stable"):
        h = boxes[i, 3] - boxes[i, 1]
        for k in range(len(lines) - 1, -1, -1):
            top, bot = ext[k]
            if top <= cy[i] <= bot and min(bot, boxes[i, 3]) - max(top, boxes[i, 1]) >= 0.4 * h:
                lines[k].append(int(i))
                b = boxes[lines[k]]
                ext[k] = (float(np.median(b[:, 1])), float(np.median(b[:, 3])))
                break
        else:
            lines.append([int(i)])
            ext.append((float(boxes[i, 1]), float(boxes[i, 3])))
    order = np.argsort([np.median(boxes[ln][:, 1] + boxes[ln][:, 3]) / 2 for ln in lines], kind="stable")
    return [sorted(lines[k], key=lambda j: boxes[j, 0]) for k in order]


def test_group_lines_matches_the_unlimited_reference_on_random_layouts():
    rng = np.random.default_rng(2026)
    for _ in range(300):
        n = int(rng.integers(1, 40))
        h = np.exp(rng.uniform(np.log(2), np.log(200), n))
        cy, x = rng.uniform(0, 400, n), rng.uniform(0, 400, n)
        boxes = np.stack([x, cy - h / 2, x + 20, cy + h / 2], 1)
        assert common.group_lines(boxes) == _group_lines_reference(boxes)


def test_group_lines_column_split_is_opt_in():
    # two columns side by side: a label on the left, a value far to the right
    boxes = np.array([[0, 0, 30, 10], [34, 0, 60, 10], [300, 1, 330, 11], [0, 20, 30, 30]], float)
    assert common.group_lines(boxes) == [[0, 1, 2], [3]]  # default: unchanged reading order
    assert common.group_lines(boxes, split_gap=common.SEGMENT_GAP) == [[0, 1], [2], [3]]
    assert common.group_lines(np.zeros((0, 4)), split_gap=2.0) == []






# ---------------------------------------------------------------- scanner stage decision

def test_scanner_crop_is_used_only_when_safe():
    pytest.importorskip("torch")
    from ocr_scanner.pipeline import scanner_decision
    quad = [[100, 100], [700, 100], [700, 900], [100, 900]]
    inside = np.array([[200, 200, 300, 220], [400, 500, 500, 520]], float)
    page = {"page_found": True, "confidence": 0.9, "corners": quad}
    assert scanner_decision(page, inside, 1000, 1000)[0] is True
    outside = np.vstack([inside, [[800, 950, 900, 970]]])
    assert scanner_decision(page, outside, 1000, 1000)[0] is False  # the crop would lose a word
    assert scanner_decision(dict(page, page_found=False), inside, 1000, 1000)[0] is False
    assert scanner_decision(dict(page, confidence=0.3), inside, 1000, 1000)[0] is False
    assert scanner_decision(page, np.zeros((0, 4)), 1000, 1000)[0] is False
    full = dict(page, corners=[[5, 5], [995, 5], [995, 995], [5, 995]])
    assert scanner_decision(full, inside, 1000, 1000)[0] is False  # nothing to gain from the warp


def test_scanner_crop_threshold_is_the_scanners_own():
    pytest.importorskip("torch")
    from ocr_scanner import pipeline
    from ocr_scanner.page import infer
    assert pipeline.SCAN_MIN_CONF == infer.MIN_CONFIDENCE
    quad = [[100, 100], [700, 100], [700, 900], [100, 900]]
    page = {"page_found": True, "confidence": infer.MIN_CONFIDENCE - 0.01, "corners": quad}
    assert pipeline.scanner_decision(page, np.array([[200, 200, 300, 220]], float), 1000, 1000)[0] is False


@pytest.mark.parametrize("reverse", [False, True], ids=["clockwise", "counter-clockwise"])
def test_inside_quad_is_the_same_for_both_windings(reverse):
    pytest.importorskip("torch")
    from ocr_scanner.pipeline import _inside
    quad = np.array([[0, 0], [10, 0], [12, 10], [-2, 10]], float)
    quad = quad[::-1] if reverse else quad
    on_edge = np.array([[5, 0], [11, 5], [5, 10], [-1, 5], [0, 0], [12, 10]], float)  # sides and corners
    assert _inside(on_edge, quad).all()
    assert _inside(np.array([[5, 5], [0.1, 0.1]], float), quad).all()
    assert not _inside(np.array([[5, -0.01], [12.6, 5], [5, 10.01], [-20, 5]], float), quad).any()


def test_transparent_background_becomes_white():
    pytest.importorskip("torch")  # ocr.pipeline imports ocr.models, which needs torch
    from PIL import Image
    from ocr_scanner.pipeline import to_rgb
    im = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert to_rgb(im).getpixel((0, 0)) == (255, 255, 255)


# ---------------------------------------------------------------- numbers and units (safety flag)

@pytest.mark.parametrize("text", ["Ramipril 2.5mg once a day", "take two tabs nocte", "Hb 13.5 g/dL",
                                  "sats 97%", "5 mmol", "one puff prn", "Digoxin 62.5 mcg"])
def test_lines_with_numbers_or_units_are_found(text):
    assert common.has_number_or_unit(text)


@pytest.mark.parametrize("text", ["", "Review in clinic", "Dr Meera Lang", "no known allergies", "morning walk"])
def test_plain_text_lines_are_not_flagged(text):
    assert not common.has_number_or_unit(text)


# Names, initials and headings that hold a unit-like word but no number (invented).
COLLISIONS = ["Mehta OD Clinic, Station Road", "Dr L Example", "G Sample, Pharmacist", "Department of Mol Biology",
              "Tab Pharmacy, High Street", "Caps and gowns must be worn", "IU Health partner clinic",
              "Prn as directed by the doctor", "BD Diagnostics Ltd", "Mane Street Surgery", "Name: L Sample",
              "ML Sample", "Dl Sample", "Initials: A G", "TDS Medical Group", "Test Result Units Reference range"]


@pytest.mark.parametrize("text", COLLISIONS)
def test_unit_like_words_without_a_number_are_not_flagged(text):
    assert not common.has_number_or_unit(text)
    assert not common.number_lost(text) and not common.has_misread_number(text)


@pytest.mark.parametrize("text", [
    "1 tab od", "l tab od",  # a unit after a number, or after another unit that counted
    "InSulin O Units", "Insulin glargine IZ Units", "lnsulin lO Units",  # digits read as look-alike letters
    "Morphine S ML", "5 ML", "ten units", "Omeprazole mg", "Dose in mL", "Hb in g/dL", "Na in mmol/L",
])
def test_units_next_to_a_number_or_in_their_usual_case_are_flagged(text):
    assert common.has_number_or_unit(text)


def test_a_unit_without_its_number_is_a_lost_number():
    assert common.number_lost("Omeprazole mg") and common.number_lost("InSulin O Units")
    assert not common.number_lost("Omeprazole 20 mg") and not common.number_lost("Review in clinic")


# Each unit needs its own quantity right before it (invented lines). A list number, a duration or another
# medicine's dose on the same line does not stand in for it.
LOCAL_DOSES = [
    ("Omeprazole mg", True), ("1. Omeprazole mg", True), ("Omeprazole mg for 7 days", True),
    ("Omeprazole mg x 30 days", True), ("Amlodipine 5 mg and Omeprazole mg", True),
    ("Omeprazole mg, Amlodipine 5 mg", True), ("2) Omeprazole mg", True), ("InSulin O Units", True),
    ("Insulin lO Units at 8 pm", True),  # look-alike letters are no quantity, whatever else is on the line
    ("1. Omeprazole 20 mg", False), ("Omeprazole 20 mg for 7 days", False), ("Ramipril 2.5 mg", False),
    ("Ramipril .5 mg", False), ("Ramipril 0.5 mg", False), ("Ramipril 2.5mg once a day", False),
    ("Paracetamol 1-2 tabs", False), ("1 tab od", False), ("Sodium 139 mmol/L", False),
    ("Haemoglobin 13.2 g/dL 12.0-15.5", False), ("1. Tab Amlodipine 5 mg OD x 30 days", False),
    ("Syrup 125 mg/5 ml", False), ("Paracetamol 500 mg as needed prn", False), ("BP 120/80 mmHg", False),
]


@pytest.mark.parametrize("text,lost", LOCAL_DOSES)
def test_each_unit_needs_its_own_quantity(text, lost):
    assert common.has_number_or_unit(text)
    assert common.number_lost(text) is lost


@pytest.mark.parametrize("text,lost", LOCAL_DOSES)
def test_printed_line_warning_follows_its_own_quantity(text, lost):
    """A v2 printed-only line: the prominent confirm_numbers warning for a unit without its number, the
    quieter has_numbers note otherwise; the same through the API's _line, which keeps the text as read."""
    pytest.importorskip("flask")
    from ocr_scanner.api import _line
    ln = {"text": text, "box": [0, 0, 10, 10], "confidence": 0.95, "script": "printed"}
    ln["confirm_numbers"] = common.line_confirm_numbers(ln, script_known=True)
    ln["has_numbers"] = common.has_number_or_unit(text)
    out = _line(ln)
    assert out["confirm_numbers"] is lost and out["has_numbers"] is True and out["text"] == text


# Correct print that holds a count, a frequency or a form but no dose: no "number lost" warning. Doses that
# are gone keep it (invented lines).
NO_LOST_NUMBER = ["Take one tablet at night", "Take two tablets twice daily", "Half a tablet in the morning",
                  "One puff when needed", "Two drops in each eye tds", "Eye drops nocte", "Apply the cream bd",
                  "Salbutamol inhaler prn", "Paracetamol tablets as needed", "Bo Tab and Sons Chemists",
                  "Paracetamol 500 mg two tablets", "tab Metformin 500 mg", "cap Omeprazole 20 mg",
                  "1. tab Ramipril 2.5 mg", "tabs Paracetamol 1 g prn", "Glucose (mmol/L) 5.4", "Glucose mmol/L 5.4",
                  "Haemoglobin (g/dL) 13.2", "Potassium mmol/L 4.2 3.5-5.0", "Test (units) Result Reference range",
                  "Test Units Result"]
STILL_LOST = ["Omeprazole mg", "1. Omeprazole mg", "Amlodipine 5 mg and Omeprazole mg", "Omeprazole mg, Amlodipine 5 mg",
              "Omeprazole mg for 7 days", "Omeprazole mg 7 days", "Omeprazole mg 1 tab od", "Omeprazole mg x 14 days",
              "InSulin O Units", "Take tab nocte", "Amitriptyline nocte", "Bisoprolol od", "Paracetamol prn",
              "Paracetamol g prn", "Amitriptyline mg nocte", "tab Metformin mg", "Glucose (mmol/L)",
              "Glucose mmol/L S.4", "Haemoglobin (g/dL) l3.2", "Ferritin (ug/L) 4S", "Haemoglobin 11.8 q/dL"]


@pytest.mark.parametrize("text", NO_LOST_NUMBER)
def test_counts_frequencies_forms_and_lab_columns_are_not_lost_numbers(text):
    assert not common.number_lost(text), common.units_without_quantity(text)
    ln = {"text": text, "script": "printed"}
    assert common.line_confirm_numbers(ln, script_known=True) is False
    assert common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=True) is False


@pytest.mark.parametrize("text", STILL_LOST)
def test_doses_that_are_gone_are_still_lost_numbers(text):
    assert common.number_lost(text), text
    assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True) is True


@pytest.mark.parametrize("text,flag", [
    ("Levothyroxine 50 mcq OD", True), ("Lactulose 10 mI bd", True), ("Haemoglobin 11.8 q/dL", True),
    ("Metformin 500 my bd", True), ("Atorvastatin 20 rng", True),
    ("Levothyroxine 50 mcg OD", False), ("Lactulose 10 mL bd", False), ("Haemoglobin 11.8 g/dL", False),
    ("Since 2019 my blood pressure is fine", False), ("In 2024 my dose was reduced", False),
])
def test_misread_units_after_digits_only_with_the_option(text, flag):
    assert common.has_misread_unit(text) is flag
    ln = {"text": text, "script": "printed"}
    assert common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=True) is (flag or common.number_lost(text))
    if text != "Haemoglobin 11.8 q/dL":  # that one also lost the unit of its value ("dL" without a number)
        assert common.line_confirm_numbers(ln, script_known=True) is False  # off by default


@pytest.mark.parametrize("text,flag", [
    ("Metformin SOO my", True), ("Warfarin B my", True), ("Levothyroxine SO mcq", True), ("Ramipril Z.S my", True),
    ("So my doctor said to continue", False), ("Ask Bo my pharmacist", False), ("Bo Tab and Sons Chemists", False),
    ("OBS stable overnight", False), ("ZOO Road Pharmacy", False), ("Is my dose right", False), ("Boss my manager", False),
])
def test_capitalised_names_are_not_misread_numbers(text, flag):
    assert common.has_misread_number(text) is flag


@pytest.mark.parametrize("text", ["Insulin Il units", "Insulin Sl units", "Insulin Ill units", "Metformin Bl mg"])
def test_capitalised_look_alikes_without_a_vowel_are_misread_numbers(text):
    """"Il" (11), "Sl" (51), "Bl" (81): name-shaped but with no vowel, so still digits read as letters."""
    assert common.has_number_or_unit(text) and common.number_lost(text)
    assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True) is True
    routed = {"text": text, "script": "handwritten", "handwriting_text": text, "printed_text": text}
    assert common.line_confirm_numbers(routed, script_known=True) is True


@pytest.mark.parametrize("text", ["Insulin Io units", "Insulin Zo units", "Insulin So units", "Aspirin Bo mg",
                                  "Insulin Io units at night"])
def test_capitalised_look_alikes_with_o_before_a_unit_are_misread_numbers(text):
    """"o" is the look-alike of 0, so "Io" (10), "Zo" (20), "So" (50) right before a unit are numbers, on
    printed, handwriting-routed and (see test_ocr_api) v1 lines."""
    assert common.has_number_or_unit(text) and common.number_lost(text)
    assert common.has_misread_number(text)
    assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True) is True
    routed = {"text": text, "script": "handwritten", "handwriting_text": text, "printed_text": text}
    assert common.line_confirm_numbers(routed, script_known=True) is True


@pytest.mark.parametrize("text", ["Bo Tab and Sons Chemists", "So my doctor said to continue", "Ask Bo my pharmacist",
                                  "Timolol OS drops", "Latanoprost OS nocte", "Eye drops nocte", "So tablets were stopped"])
def test_capitalised_words_before_a_name_or_word_stay_clean(text):
    for misread in (False, True):
        assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True,
                                           flag_misread_digits=misread) is False


@pytest.mark.parametrize("text,flag", [
    ("So units were checked twice", False), ("So tablets were stopped", False), ("So my doctor said to continue", False),
    ("Io Health Clinic", False), ("Zo Pharmacy", False), ("So drops are not needed", False), ("So caps must be worn", False),
    ("Insulin Io units", True), ("Insulin Zo units", True), ("Insulin So units", True), ("Insulin Io units at night", True),
    ("Insulin Il units", True), ("Io units at night", True), ("So units", True),
    ("So units are counted at the pharmacy", False), ("So units given", True), ("So units subcutaneously", True),
    ("Zo mg daily", True), ("So units should be checked", False), ("So units insulin given", True),
])
def test_a_capitalised_word_that_starts_a_sentence_is_not_a_misread_number(text, flag):
    """With the misread-digit check off and on (v2 printed lines) the same answer: a sentence that starts
    "So units were ..." is prose; "Insulin So units" and "Io units at night" are lost doses."""
    for misread in (False, True):
        assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True,
                                           flag_misread_digits=misread) is flag, (text, misread)
    if text in ("So units were checked twice", "So units are counted at the pharmacy"):
        assert not common.has_number_or_unit(text)  # v1 gives no flag either
    if flag:  # a dose line that starts with a misread number: v1 (script unknown) flags it too
        assert common.line_confirm_numbers({"text": text}, script_known=False, flag_misread_digits=True)


@pytest.mark.parametrize("text,lost", [
    ("Analyte (mmol/L)", False), ("Test Result Units Reference range", False), ("Result (mmol/L) Reference range", False),
    ("Test (units)", False),
    ("Result mmol/L", True), ("Value (mg)", True), ("Reference range mmol/L", True), ("Glucose Result mmol/L", True),
    ("Glucose (mmol/L)", True),
])
def test_unit_headers_need_a_column_name_or_columns_on_both_sides(text, lost):
    assert common.number_lost(text) is lost


@pytest.mark.parametrize("text,lost", [
    ("Salbutamol puffs prn", True), ("Salbutamol tabs bd", True),  # the count went missing
    ("Paracetamol tablets as needed", False), ("Eye drops nocte", False), ("Ear drops bd", False),
    ("Analyte (mmol/L)", False), ("Test Units Result", False),  # column headers
    ("Glucose (mmol/L)", True), ("Potassium mmol/L", True),  # a test whose value went missing
])
def test_plural_counts_and_unit_headers(text, lost):
    assert common.number_lost(text) is lost
    assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True) is lost


@pytest.mark.parametrize("text,flag", [
    ("Timolol OS drops", False), ("Timolol OS drops bd", False), ("Apply to OS", False),  # OS: left eye
    ("Levothyroxine SO mcq", True), ("Warfarin SO mg", True),  # capitals before a dose unit: 50
])
def test_look_alike_words_are_words_except_in_capitals_before_a_dose_unit(text, flag):
    assert common.has_misread_number(text) is flag
    ln = {"text": text, "script": "printed"}
    assert common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=True) is flag


M = "Metformin SOO my"
ROUTINGS = {  # (a) printed only, (b) handwriting reading shown, (c) printed reading kept after handwriting
    "a": [{"text": M, "script": "printed"}],
    "b": [{"text": M, "script": "handwritten", "handwriting_text": M, "printed_text": "Metformin twice daily"},
          {"text": "Metformin twice daily", "script": "handwritten", "handwriting_text": "Metformin twice daily",
           "printed_text": M}],
    "c": [{"text": M, "script": "printed", "handwriting_text": "Metformin twice daily"},
          {"text": "Metformin twice daily", "script": "printed", "handwriting_text": M}],
}


@pytest.mark.parametrize("routing,k", [(r, k) for r, lines in ROUTINGS.items() for k in range(len(lines))])
def test_misread_digits_are_looked_for_in_every_reading_when_asked(routing, k):
    ln = ROUTINGS[routing][k]
    assert common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=True) is True
    assert common.line_confirm_numbers(ln, script_known=True) is False  # off: as before


@pytest.mark.parametrize("ln,flag", [
    ({"text": "InSulin O Units", "script": "printed"}, True),
    ({"text": "Ramipril Z.S my", "script": "handwritten", "handwriting_text": "Ramipril Z.S my",
      "printed_text": "Ramipril 2.5 mg"}, True),  # the dose is only in the other reading
    ({"text": "Dr L Example", "script": "printed"}, False), ({"text": "Mehta OD Clinic", "script": "printed"}, False),
    ({"text": "Test Result Units Reference range", "script": "printed"}, False),
])
def test_confirm_numbers_coverage(ln, flag):
    for misread in (False, True):
        assert common.line_confirm_numbers(ln, script_known=True, flag_misread_digits=misread) is flag
    if not flag:
        assert not common.has_number_or_unit(ln["text"])


@pytest.mark.parametrize("text,flag", [
    ("Metformin SOO my twice daily", True), ("Atorvastatin ZO mg at night", True), ("Ramipril Z.S my", True),
    ("Metformin 500 mg", False),  # real digits: not a misreading
    ("So my doctor said to continue", False), ("Mehta OD Clinic", False), ("Dr L Example", False),
])
def test_digits_misread_as_letters_before_a_unit(text, flag):
    assert common.has_misread_number(text) is flag


# ---------------------------------------------------------------- empty lines

def fake_printed_pipeline(texts_per_line):
    """A real OcrPipeline whose detector and recogniser are stand-ins: one word box per entry of
    texts_per_line (a list of lines, each a list of word texts), lines 40 px apart. Returns the pipeline."""
    pytest.importorskip("torch")
    from ocr_scanner.pipeline import OcrPipeline
    boxes, texts = [], []
    for li, words in enumerate(texts_per_line):
        for k, t in enumerate(words):
            boxes.append([20 + 80 * k, 20 + 40 * li, 90 + 80 * k, 44 + 40 * li])
            texts.append(t)
    p = object.__new__(OcrPipeline)
    p.use_scanner, p.scanner_model, p.name = False, None, {"detector": "fake", "recogniser": "fake"}
    p.detect = lambda arr: (np.array(boxes, float).reshape(-1, 4), np.full(len(boxes), 0.9))
    p.recognise = lambda arr, b: [(t, 0.9 if t.strip() else 0.1) for t in texts]
    return p


EMPTY_AROUND = [[""], ["Total", "9.00"], ["", " "], ["Paid"], [" "]]  # empty before, between and after


def test_v1_leaves_out_lines_that_read_as_empty():
    from PIL import Image
    p = fake_printed_pipeline(EMPTY_AROUND)
    r = p.run(Image.new("RGB", (400, 240), "white"))
    assert [ln["text"] for ln in r["lines"]] == ["Total 9.00", "Paid"] and r["text"] == "Total 9.00\nPaid"
    assert len(r["words"]) == 7  # every word box stays
    assert [w["line"] for w in r["words"]] == [None, 0, 0, None, None, 1, None]
    for i, ln in enumerate(r["lines"]):
        assert [r["words"][w]["text"] for w in ln["words"]] == ln["text"].split()
        assert all(r["words"][w]["line"] == i for w in ln["words"])
    assert r["words"][1]["box"] == [20.0, 60.0, 90.0, 84.0]  # boxes unchanged


def test_the_printed_pass_can_keep_empty_lines_for_the_handwriting_reader():
    from PIL import Image
    p = fake_printed_pipeline(EMPTY_AROUND)
    r = p.run(Image.new("RGB", (400, 240), "white"), retain_empty_lines=True)
    assert [ln["text"] for ln in r["lines"]] == ["", "Total 9.00", "  ", "Paid", " "]
    assert [w["line"] for w in r["words"]] == [0, 1, 1, 2, 2, 3, 4]


def test_cli_v1_output_has_no_empty_lines_and_the_v2_keys(monkeypatch, capsys, tmp_path):
    import json
    from PIL import Image
    from ocr_scanner import cli, pipeline
    p = fake_printed_pipeline(EMPTY_AROUND)
    monkeypatch.setattr(pipeline.OcrPipeline, "load", classmethod(lambda cls, *a, **k: p))
    img = tmp_path / "page.png"
    Image.new("RGB", (400, 240), "white").save(img)
    assert cli.main([str(img), "--v1", "--json", "-", "--quiet"]) == 0
    out = capsys.readouterr().out
    res = json.loads(out)  # stdout holds only the JSON
    assert res["text"] == "Total 9.00\nPaid" and [w["line"] for w in res["words"]] == [None, 0, 0, None, None, 1, None]
    assert res["confidences"] == [ln["confidence"] for ln in res["lines"]]
    assert res["preprocessing"] == {"quarter_turns": 0, "orientation_confidence": None, "deskew_degrees": 0.0,
                                    "flip_check": None}
    assert {"text", "confidences", "lines", "words", "preprocessing", "page", "source", "scanner", "models", "seconds",
            "pipeline", "image"} <= set(res)


def test_api_v1_output_has_no_empty_lines(monkeypatch):
    pytest.importorskip("flask")
    import io
    from PIL import Image
    from ocr_scanner import api, server
    p = fake_printed_pipeline(EMPTY_AROUND)
    monkeypatch.setattr(api, "_pipeline", p)
    buf = io.BytesIO()
    Image.new("RGB", (400, 240), "white").save(buf, "PNG")
    r = server.create_app().test_client().post("/api/ocr", data={"image": (io.BytesIO(buf.getvalue()), "p.png")},
                                               content_type="multipart/form-data")
    body = r.get_json()
    assert r.status_code == 200 and body["pipeline"] == "v1"
    assert [ln["text"] for ln in body["lines"]] == ["Total 9.00", "Paid"]
    assert [w["line"] for w in body["words"]] == [None, 0, 0, None, None, 1, None]


# ---------------------------------------------------------------- joined misread doses, micro sign, ranges

JOINED_MISREAD_DOSES = ["Metformin SOOmy", "Ramipril Z.Smy", "Levothyroxine SOmcq", "Metformin ZOrng", "Lactulose lOmI"]


@pytest.mark.parametrize("text", JOINED_MISREAD_DOSES)
def test_a_joined_misread_dose_is_a_misread_number(text):
    assert common.has_misread_number(text)
    on = common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True, flag_misread_digits=True)
    off = common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True, flag_misread_digits=False)
    assert on is True and off is False  # flagged only with the misread-digit check on
    # in another reading (the printed text kept beside a chosen handwriting reading) it counts too
    alt = {"text": "Metformin twice daily", "printed_text": text, "script": "handwritten"}
    assert common.line_confirm_numbers(alt, script_known=True, flag_misread_digits=True)


@pytest.mark.parametrize("text", JOINED_MISREAD_DOSES)
def test_v1_cli_and_api_flag_a_joined_misread_dose(text, monkeypatch):
    from ocr_scanner.cli import v1_line_flags
    ln = {"text": text, "box": [0, 0, 10, 10], "confidence": 0.95}
    assert v1_line_flags(ln)["confirm_numbers"] is True
    monkeypatch.setattr(common, "FLAG_MISREAD_DIGITS", False)
    assert v1_line_flags(ln)["confirm_numbers"] is False
    flask = pytest.importorskip("flask")  # noqa: F841
    from ocr_scanner.api import _line
    assert _line(ln, flag_misread_digits=True)["confirm_numbers"] is True
    assert _line(ln, flag_misread_digits=False)["confirm_numbers"] is False


# all nine misread suffixes, joined to a quantity with digits (q only before dL or L)
@pytest.mark.parametrize("text", ["Levothyroxine 50mcq", "Metformin 500my", "Atorvastatin 20rng", "Lactulose 10mI",
                                  "Ramipril 2.5mq", "Syrup 5rnl", "Syrup 5rnL", "Warfarin 5rncg", "Glucose 5.4rnmol/L",
                                  "Haemoglobin 11.8q/dL", "Haemoglobin 11.8q/L"])
def test_a_joined_misread_unit_is_found(text):
    assert common.has_misread_unit(text)
    assert common.line_confirm_numbers({"text": text, "script": "printed"}, script_known=True, flag_misread_digits=True)


def test_every_misread_suffix_is_covered():
    assert common._MISREAD_UNITS == {"my", "rng", "mq", "mI", "rnl", "rnL", "rncg", "mcq", "rnmol"}


@pytest.mark.parametrize("text", ["Drug 5q", "Haemoglobin 11.8q", "Take 5q daily", "5q/mg", "Glucose 5 q mmol"])
def test_a_bare_q_is_not_a_misread_unit(text):
    assert not common.has_misread_unit(text)


@pytest.mark.parametrize("text", ["gloomy", "academy", "army", "enemy", "anatomy", "slimy", "Blog", "Solo", "Somy",
                                  "Bomy", "Ismy", "Osmy", "Sosmy", "lomy", "ID5OOmg", "RX-50mcq", "500my_1",
                                  "Since 2019 my blood pressure", "Since 2019my blood pressure",
                                  "The gloomy academy army", "Blog post by Solo"])
def test_words_and_identifiers_are_not_misread_doses(text):
    assert not common.has_misread_number(text)
    assert not common.has_misread_unit(text)
    assert not common.number_lost(text)
    # a year or an ID with digits may still get the separate unknown-script flag (any number counts there)
    assert common.line_confirm_numbers({"text": text}, script_known=False, flag_misread_digits=True) \
        is common.has_number_or_unit(text)


def test_capital_so_before_a_dose_unit_is_still_50():
    assert common.has_misread_number("Levothyroxine SOmcq") and common.has_misread_number("Levothyroxine SO mcq")
    assert not common.has_misread_number("Levothyroxine Somcq")  # a capitalised word, not a number


@pytest.mark.parametrize("micro", ["\u00b5g", "\u03bcg"])  # the micro sign and Greek mu
def test_micrograms_with_either_mu(micro):
    assert common.number_lost(f"Levothyroxine {micro}")  # the quantity is missing
    assert not common.number_lost(f"Levothyroxine 50 {micro}")  # separated
    assert not common.number_lost(f"Levothyroxine 50{micro}")  # joined
    assert common.has_number_or_unit(f"Levothyroxine {micro}")


@pytest.mark.parametrize("dash", ["-", "\u2013", "\u2212", "\u2014"])  # hyphen, en dash, minus, em dash
def test_ranges_with_any_dash_are_quantities(dash):
    assert not common.number_lost(f"Paracetamol 1{dash}2 mg")
    assert not common.number_lost(f"1{dash}2 tabs")
    assert [common._is_quantity(p) for p in common._parts(f"1{dash}2 tabs")] == [True, False]


def test_the_text_itself_is_not_changed():
    """The character mapping is for parsing only: lines keep what the reader read."""
    text = "Levothyroxine 50 \u03bcg 1\u22122 tabs"
    assert common._parts(text) == ["Levothyroxine", "50", "\u00b5g", "1\u20132", "tabs"]
    assert text == "Levothyroxine 50 \u03bcg 1\u22122 tabs"


# ---------------------------------------------------------------- lazy page-scanner import, bundled weights, model_root



def test_pipeline_load_takes_checkpoints_from_model_root(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from ocr_scanner import models, pipeline
    got = {}
    monkeypatch.setattr(models, "load_det", lambda ckpt=None, pretrained=None: got.update(det=ckpt, det_pre=pretrained))
    monkeypatch.setattr(models, "load_rec", lambda ckpt=None, pretrained=None: got.update(rec=ckpt, rec_pre=pretrained))
    monkeypatch.setattr(pipeline.OcrPipeline, "__init__",
                        lambda self, d, r, use_scanner=True, name="custom", model_root=None:
                        got.update(name=name, model_root=model_root) or None)
    with pytest.raises(FileNotFoundError, match="no fine-tuned checkpoint"):
        pipeline.OcrPipeline.load("finetuned", model_root=str(tmp_path))
    rec = tmp_path / "models" / "ocr" / "rec_crnn_mobilenet_v3_large_ft.pt"
    rec.parent.mkdir(parents=True)
    rec.write_bytes(b"x")  # one byte: a cut-off copy is not a checkpoint
    with pytest.raises(FileNotFoundError, match="no fine-tuned checkpoint"):
        pipeline.OcrPipeline.load("finetuned", model_root=str(tmp_path))
    rec.write_bytes(b"x" * 1024)  # big enough to be tried (a size screen, not an integrity check)
    pipeline.OcrPipeline.load("finetuned", model_root=str(tmp_path))
    doctr = tmp_path / "models" / "doctr"
    assert got == {"det": None, "rec": str(rec), "name": {"detector": "pretrained", "recogniser": "finetuned"},
                   "model_root": str(tmp_path), "det_pre": str(doctr / "fast_base-688a8b34.pt"),
                   "rec_pre": str(doctr / "crnn_mobilenet_v3_large_pt-f5259ec2.pt")}
    got.clear()
    pipeline.OcrPipeline.load("finetuned")  # the default: the bundled files (models.py picks them)
    assert got["det"] is None and got["det_pre"] is None and got["rec"] == models.REC_CKPT


def test_scanner_model_is_looked_up_in_model_root(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from ocr_scanner import pipeline
    from ocr_scanner.page import infer
    calls = []
    monkeypatch.setattr(infer, "load_model", lambda path=None: calls.append(path) or {"path": path})
    assert pipeline.load_scanner_model() == {"path": None}  # the default: the bundled model (infer.MODEL_PATH)
    assert pipeline.load_scanner_model(str(tmp_path)) == {"path": None}  # nothing there: the same
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "scanner.joblib").write_bytes(b"x")
    assert pipeline.load_scanner_model(str(tmp_path)) == {"path": str(tmp_path / "models" / "scanner.joblib")}


def test_the_pipeline_imports_the_page_scanner_only_when_its_stage_is_used():
    """import ocr_scanner.pipeline, and OcrPipeline(use_scanner=False).run, load no page-scanner model code."""
    pytest.importorskip("torch")
    import subprocess
    import sys
    code = ("import sys, numpy as np; import ocr_scanner.pipeline as p; "
            "page = lambda: sorted(m for m in sys.modules if m.startswith('ocr_scanner.page')); before = page(); "
            "o = object.__new__(p.OcrPipeline); o.use_scanner, o.scanner_model, o.name = False, None, 'x'; "
            "o.detect = lambda a: (np.zeros((0, 4)), np.zeros(0)); o.recognise = lambda a, b: []; "
            "from PIL import Image; o.run(Image.new('RGB', (40, 30))); print(before, page())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.stdout.strip() == "[] ['ocr_scanner.page', 'ocr_scanner.page.convert']", out.stdout + out.stderr


def _no_download(monkeypatch, tmp_path):
    """Point docTR's cache at an empty folder and make any download attempt fail the test."""
    import importlib
    monkeypatch.setenv("DOCTR_CACHE_DIR", str(tmp_path))

    def no_download(*a, **k):
        raise AssertionError("tried to download weights")
    for name in ("doctr.models.utils.pytorch", "doctr.utils.data"):
        monkeypatch.setattr(importlib.import_module(name), "download_from_url", no_download)


@pytest.mark.parametrize("stage", ["detector", "recogniser", "recogniser_pretrained"])
def test_every_docTR_model_loads_from_the_bundled_file(monkeypatch, tmp_path, stage):
    """The detector (docTR's pretrained fast_base) and both recognisers come from weights/, never from
    docTR's download cache; every weight matches the file."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("doctr")
    from ocr_scanner import models
    _no_download(monkeypatch, tmp_path)
    if stage == "detector":
        model, path = models.load_det(), common.DET_PRETRAINED
    elif stage == "recogniser":
        model, path = models.load_rec(ckpt=models.REC_CKPT), models.REC_CKPT
    else:
        model, path = models.load_rec(), common.REC_PRETRAINED
    ck = torch.load(path, map_location="cpu")
    ck = ck["model"] if "model" in ck else ck
    sd = model.state_dict()
    assert list(sd) == list(ck) and all(torch.equal(sd[k], ck[k]) for k in sd)


def test_a_named_but_missing_checkpoint_raises(tmp_path):
    pytest.importorskip("torch")
    from ocr_scanner import models
    with pytest.raises(FileNotFoundError):
        models.load_rec(ckpt=str(tmp_path / "missing.pt"))


def test_bundled_weights_match_the_manifest():
    """Every file in weights/ is listed in weights/MANIFEST.json with its size and SHA-256, and the reverse."""
    import hashlib
    import json
    root = common.WEIGHTS_DIR
    with open(os.path.join(root, "MANIFEST.json")) as f:
        manifest = json.load(f)["files"]
    on_disk = {os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/")
               for d, _, names in os.walk(root) for n in names if n != "MANIFEST.json"}
    assert on_disk == set(manifest)
    for rel, meta in manifest.items():
        path = os.path.join(root, rel)
        assert os.path.getsize(path) == meta["bytes"] < 100 * 1024 * 1024, rel  # GitHub's per-file limit
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        assert h.hexdigest() == meta["sha256"], rel


@pytest.mark.parametrize("layout, expect", [
    ("real", "real"),  # the fine-tuned file loads
    ("broken real + synthetic", "synthetic"),  # an unreadable fine-tuned file falls back to the synthetic one
    ("broken real only", "default"),  # nothing loads there: the bundled default
    ("neither", "default"),
])
def test_custom_root_scanner_models_are_tried_in_order(tmp_path, layout, expect):
    pytest.importorskip("torch")
    import shutil
    from ocr_scanner import pipeline
    from ocr_scanner.page import infer
    bundled = common.model_files()
    versions = {k: infer.load_model(bundled[f"scanner_{k}"])["model_version"] for k in ("real", "synthetic")}
    versions["default"] = infer.load_model()["model_version"]
    assert versions["real"] != versions["synthetic"]
    files = common.model_files(str(tmp_path))
    os.makedirs(os.path.dirname(files["scanner_real"]))
    if layout == "real":
        shutil.copy(bundled["scanner_real"], files["scanner_real"])
    elif layout.startswith("broken real"):
        with open(files["scanner_real"], "wb") as f:
            f.write(b"not a joblib file")
    if layout.endswith("synthetic"):
        shutil.copy(bundled["scanner_synthetic"], files["scanner_synthetic"])
    assert pipeline.load_scanner_model(str(tmp_path))["model_version"] == versions[expect]

