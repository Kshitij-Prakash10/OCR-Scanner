"""Tests for Work Package 1 (Agent 1): slope-aware row reconstruction, superscripts/quotes, and two-column opt-in
(E-01, E-08, E-17; A-01, A-02)."""
from __future__ import annotations

import numpy as np
import pytest

from ocr_scanner import common


def test_ambiguous_four_box_layout_falls_back_without_independent_slope_support():
    """Four isolated boxes at wide gap admit multiple interpretations (two sloped rows vs staggered cells);
    without intermediate word-pair support, estimate_line_slope falls back cleanly to 0.0."""
    boxes = np.array([[0, 0, 30, 10], [200, 15, 240, 25], [0, 15, 30, 25], [200, 30, 240, 40]], float)
    assert common.estimate_line_slope(boxes) == 0.0
    assert common.group_lines(boxes) == [[0], [2, 1], [3]]


def test_supported_sloped_rows_reconstruct_exact_membership():
    """With aligned intermediate words providing independent baseline-slope support, two sloped rows
    reconstruct to exact row membership including right-hand prices across a wide gap."""
    # Two rows tilted +4.3 deg (dy = +15 px over dx = 200 px -> slope = 0.075), 3 words on left + price on right
    slope = 15.0 / 200.0
    rows_spec = [
        [(0, 45), (55, 100), (110, 155), (260, 310)],
        [(0, 45), (55, 100), (110, 155), (260, 310)],
    ]
    boxes, expected = [], []
    idx = 0
    for r, spans in enumerate(rows_spec):
        row_ids = []
        for x0, x1 in spans:
            xm = 0.5 * (x0 + x1)
            y0 = 20.0 + r * 18.0 + slope * xm
            boxes.append([x0, y0, x1, y0 + 11.0])
            row_ids.append(idx)
            idx += 1
        expected.append(row_ids)
    arr = np.array(boxes, float)
    est = common.estimate_line_slope(arr)
    assert est == pytest.approx(slope, abs=0.01)
    assert common.group_lines(arr) == expected


@pytest.mark.parametrize("angle_deg", [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0])
def test_sloped_receipt_rows_keep_each_price_on_its_item(angle_deg):
    """E-01 / A-01: receipt rows at +-2, +-4, +-6 deg with a wide horizontal price column keep every
    right-hand price paired with its own medicine/item row."""
    slope = float(np.tan(np.radians(angle_deg)))
    items = [
        (["1", "AMLODIPINE", "5MG"], "18,000"),
        (["2", "METFORMIN", "500MG"], "11,000"),
        (["1", "OMEPRAZOLE", "20MG"], "13,000"),
        (["1", "ATORVASTATIN", "40MG"], "12,000"),
        (["TOTAL", "DUE"], "54,000"),
        (["CASH", "TENDERED"], "104,000"),
    ]
    boxes, texts, expected = [], [], []
    for r, (words_left, price) in enumerate(items):
        row_ids = []
        x = 40.0
        for w in words_left:
            w_px = max(32.0, 11.0 * len(w))
            xm = x + 0.5 * w_px
            y0 = 100.0 + r * 40.0 + slope * xm
            boxes.append([x, y0, x + w_px, y0 + 22.0])
            texts.append(w)
            row_ids.append(len(texts) - 1)
            x += w_px + 14.0
        px0, px1 = 780.0, 865.0
        py0 = 100.0 + r * 40.0 + slope * (0.5 * (px0 + px1))
        boxes.append([px0, py0, px1, py0 + 22.0])
        texts.append(price)
        row_ids.append(len(texts) - 1)
        expected.append(row_ids)

    arr = np.array(boxes, float)
    original_copy = arr.copy()
    groups = common.group_lines(arr)
    assert np.array_equal(arr, original_copy)  # original boxes untouched
    assert groups == expected
    lines_txt = common.page_text(texts, arr).splitlines()
    assert lines_txt[4] == "TOTAL DUE 54,000"
    assert lines_txt[5] == "CASH TENDERED 104,000"


def test_cord_035_sheared_warp_boxes_pair_total_54000_and_cash_104000():
    """Real derived word-box regression from cord_test_035 under the shearing page-scanner warp (-7 deg):
    TOTAL must group with 54,000 and CASH with 104,000 (previously TOTAL grouped with 104,000)."""
    # Derived numeric boxes & recognised tokens from cord_test_035 warped crop (725 x 1026)
    words = [
        (":==", [31.5, 297.2, 69.2, 314.8]),
        ("2", [76.4, 415.1, 93.8, 437.9]),
        ("TWIST", [105.2, 410.6, 189.4, 434.2]),
        ("DONUT", [201.0, 399.1, 295.6, 423.0]),
        ("18,000", [582.1, 353.0, 672.4, 377.5]),
        ("1", [77.1, 452.4, 92.5, 474.8]),
        ("BANANA", [104.8, 446.8, 212.3, 470.5]),
        ("DONUT", [224.1, 433.2, 317.9, 457.1]),
        ("11,000", [584.0, 389.4, 673.1, 413.6]),
        ("1", [76.8, 489.0, 92.2, 511.2]),
        ("CREAMCHEESE", [104.5, 479.1, 292.4, 504.6]),
        ("BREAD", [304.2, 460.8, 392.0, 484.5]),
        ("13,000", [585.2, 426.1, 674.8, 450.2]),
        ("1", [77.5, 526.2, 92.9, 548.5]),
        ("FRANKFRUT", [105.0, 516.4, 253.6, 541.0]),
        ("SAUSAGE", [265.4, 498.2, 386.1, 522.4]),
        ("ROLL", [397.8, 485.0, 464.5, 508.8]),
        ("12,000", [586.5, 462.8, 675.9, 486.9]),
        ("TOTAL", [78.2, 601.5, 198.4, 636.0]),
        ("54,000", [558.0, 542.6, 678.2, 577.4]),
        ("CASH", [79.0, 642.8, 154.6, 666.5]),
        ("104,000", [572.4, 583.0, 678.8, 607.2]),
        ("CHANGE", [79.5, 679.4, 188.2, 703.2]),
        ("50,000", [587.1, 619.5, 679.4, 643.8]),
    ]
    texts = [t for t, _ in words]
    boxes = np.array([b for _, b in words], float)
    lines = common.page_text(texts, boxes).splitlines()
    assert "TOTAL 54,000" in lines
    assert "CASH 104,000" in lines
    assert "CHANGE 50,000" in lines
    assert "2 TWIST DONUT 18,000" in lines


def test_superscripts_degree_signs_and_opening_quotes_join_their_host_line():
    """A-02 / E-17: tiny boxes whose centre sorts above their host line's words attach in x-order."""
    # 1. 'Dose 10 mg/m 2' above 'Daily'
    b_sup = np.array([
        [0, 100, 60, 120],    # Dose
        [70, 100, 95, 120],   # 10
        [105, 100, 160, 120], # mg/m
        [162, 96, 170, 106],  # 2 (superscript, top 4px above, cy=101)
        [0, 140, 60, 160],    # Daily
    ], float)
    assert common.group_lines(b_sup) == [[0, 1, 2, 3], [4]]
    assert common.page_text(["Dose", "10", "mg/m", "2", "Daily"], b_sup) == "Dose 10 mg/m 2\nDaily"

    # 2. 'Temp 37 ° C'
    b_deg = np.array([
        [0, 100, 58, 120],
        [68, 100, 96, 120],
        [99, 97, 106, 105],   # degree sign
        [109, 100, 126, 120],
    ], float)
    assert common.group_lines(b_deg) == [[0, 1, 2, 3]]

    # 3. Opening quote '“ Take two'
    b_quote = np.array([
        [0, 98, 6, 106],      # “
        [8, 100, 60, 120],    # Take
        [70, 100, 120, 120],  # two
    ], float)
    assert common.group_lines(b_quote) == [[0, 1, 2]]
    assert common.page_text(["\u201c", "Take", "two"], b_quote) == "\u201c Take two"


def test_edge_cases_single_box_duplicate_centres_and_form_table_missing_cells():
    """Single boxes, duplicate centres, and form tables with missing cells remain row-first and deterministic."""
    assert common.group_lines(np.array([[10, 20, 80, 40]], float)) == [[0]]
    dup = np.array([[50, 10, 90, 30], [10, 10, 45, 30], [50, 10, 90, 30]], float)
    assert common.group_lines(dup) == [[1, 0, 2]]

    # 3-column form table with missing middle cell on row 1 (Analyte | Value | Range)
    table = np.array([
        [20, 50, 110, 70], [240, 50, 290, 70], [420, 50, 510, 70],
        [20, 90, 120, 110],                    [420, 90, 510, 110],
        [20, 130, 115, 150], [240, 130, 295, 150], [420, 130, 510, 150],
    ], float)
    assert common.group_lines(table) == [[0, 1, 2], [3, 4], [5, 6, 7]]


def test_two_column_prose_opt_in_reorders_columns_without_breaking_receipt_prices():
    """E-08: opt-in columns=True reads left prose column before right prose column, while keeping
    receipt item + right-aligned price columns row-first."""
    prose_boxes, prose_texts = [], []
    for col, x_base in enumerate((40.0, 520.0)):
        for row in range(6):
            for w in range(3):
                x0 = x_base + w * 110.0
                y0 = 80.0 + row * 36.0
                prose_boxes.append([x0, y0, x0 + 92.0, y0 + 20.0])
                prose_texts.append(f"C{col}R{row}W{w}")
    arr = np.array(prose_boxes, float)
    # Default (columns=False): row-first across full page width (6 lines)
    assert len(common.group_lines(arr)) == 6
    # Opt-in (columns=True): all 6 left-column lines, then all 6 right-column lines (12 lines)
    col_lines = common.page_text(prose_texts, arr, columns=True).splitlines()
    assert len(col_lines) == 12
    assert all(line.startswith("C0") for line in col_lines[:6])
    assert all(line.startswith("C1") for line in col_lines[6:])

    # Control: receipt with multi-word items on left and single-token prices on right stays row-first even with columns=True!
    rec_boxes = []
    for row in range(6):
        y0 = 80.0 + row * 38.0
        rec_boxes.extend([[40, y0, 120, y0 + 20], [135, y0, 230, y0 + 20], [680, y0, 760, y0 + 20]])
    rec_arr = np.array(rec_boxes, float)
    expected_rows = [[3 * r, 3 * r + 1, 3 * r + 2] for r in range(6)]
    assert common.group_lines(rec_arr, columns=False) == expected_rows
    assert common.group_lines(rec_arr, columns=True) == expected_rows
