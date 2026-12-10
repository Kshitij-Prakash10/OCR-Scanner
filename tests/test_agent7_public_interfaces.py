"""Regression tests for WP7 (Agent 7): public interfaces, empty-line removal with handwriting recovery,
HTTP 421 JSON format, request-local state restoration, CLI preflight/quiet/v1 parity, model ID sanitization,
and lazy imports."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from ocr_scanner import cli, common


# ---------------------------------------------------------------- F-10 / A-08 / E-19: empty lines & whitespace words

def test_v1_drops_empty_lines_skips_whitespace_words_and_reindexes():
    pytest.importorskip("torch")
    from ocr_scanner.pipeline import OcrPipeline

    pipe = object.__new__(OcrPipeline)
    pipe.use_scanner = False
    pipe.scanner_model = None
    pipe.name = {"detector": "fake", "recogniser": "fake"}
    boxes = np.array([
        [10, 10, 80, 30],     # line 0 (empty -> dropped)
        [10, 60, 80, 80],     # line 1 word 0: "Tab"
        [90, 60, 120, 80],    # line 1 word 1: "   " (whitespace -> skipped)
        [130, 60, 210, 80],   # line 1 word 2: "500mg"
        [10, 110, 80, 130],   # line 2 (whitespace -> dropped)
        [10, 160, 100, 180],  # line 3: "Daily"
        [10, 210, 80, 230],   # line 4 (empty -> dropped)
    ], float)
    recs = [("", 0.10), ("Tab", 0.90), ("   ", 0.20), ("500mg", 0.80), ("  ", 0.15), ("Daily", 0.95), ("", 0.05)]
    pipe.detect = lambda arr: (boxes.copy(), np.full(len(boxes), 0.9))
    pipe.recognise = lambda arr, b: list(recs)

    res = pipe.run(Image.new("RGB", (300, 260), "white"))
    assert res["text"] == "Tab 500mg\nDaily"
    assert [ln["text"] for ln in res["lines"]] == ["Tab 500mg", "Daily"]
    assert res["lines"][0]["confidence"] == pytest.approx(0.85)  # whitespace word excluded from printed mean
    assert len(res["words"]) == 7  # all word boxes preserved
    assert [w["line"] for w in res["words"]] == [None, 0, 0, 0, None, 1, None]

    # Internal callers requesting retain_empty_lines=True still receive all 5 line candidates
    res_retained = pipe.run(Image.new("RGB", (300, 260), "white"), retain_empty_lines=True)
    assert len(res_retained["lines"]) == 5


def test_v2_recovers_handwritten_line_when_printed_ocr_returns_empty(monkeypatch):
    pytest.importorskip("torch")
    from ocr_scanner.pipeline import OcrPipeline
    from ocr_scanner import scanner as S

    pipe = object.__new__(OcrPipeline)
    pipe.use_scanner = False
    pipe.scanner_model = None
    pipe.name = {"detector": "fake", "recogniser": "fake"}
    pipe.rec = None
    boxes = np.array([[20, 20, 200, 50], [20, 80, 200, 110]], float)
    pipe.detect = lambda arr: (boxes.copy(), np.array([0.9, 0.9]))
    pipe.recognise = lambda arr, b: [("", 0.10), ("Metformin 500 mg", 0.95)]

    class StubHw:
        name = "/tmp/private/weights/handwriting_v1"

        def read(self, crops):
            return [("Take 2.5 mg", 0.88)]

    sc = object.__new__(S.Scanner)
    sc.ocr = pipe
    sc.hw = StubHw()
    sc.orient = None
    sc.do_deskew = False
    sc.flip_check = False
    sc.clf = object()
    sc.postcorrect = False
    sc.mask_neighbours = False
    sc.flag_misread_digits = True
    monkeypatch.setattr(S.scriptclf, "handwritten_prob", lambda clf, crops: np.array([0.95, 0.05], dtype=np.float32))

    page = np.full((140, 240, 3), 245, np.uint8)
    page[28:44, 30:180] = 30
    res = sc.run(Image.fromarray(page))
    assert [ln["text"] for ln in res["lines"]] == ["Take 2.5 mg", "Metformin 500 mg"]
    assert res["lines"][0]["script"] == "handwritten" and res["lines"][0]["script_known"] is True
    assert res["preprocessing"]["flip_check"] is None
    assert not os.path.isabs(res["models"]["handwriting"])  # A-09: no local absolute path leaked


# ---------------------------------------------------------------- F-09 / B-13: 421 JSON error

def test_disallowed_host_returns_421_json():
    pytest.importorskip("flask")
    from ocr_scanner import server

    app = server.create_app(allowed_hosts=("127.0.0.1", "localhost"))
    client = app.test_client()
    r = client.get("/api/ocr/status", headers={"Host": "evil.example:8000"})
    assert r.status_code == 421
    assert r.is_json
    assert r.get_json() == {"error": "This server only answers requests addressed to this computer."}
    assert client.get("/api/ocr/status", headers={"Host": "localhost:8000"}).status_code == 200


# ---------------------------------------------------------------- F-15 / A-09 / A-11: state restoration & API projection

@pytest.mark.parametrize("initial_scanner,initial_deskew", [(True, True), (False, False), (True, False)])
def test_read_page_restores_external_scanner_and_deskew_on_success_and_error(monkeypatch, initial_scanner, initial_deskew):
    pytest.importorskip("flask")
    from ocr_scanner import api

    class StubOcr:
        def __init__(self, s):
            self.use_scanner = s

    class StubScanner:
        def __init__(self, s, d, fail=False):
            self.ocr = StubOcr(s)
            self.do_deskew = d
            self.fail = fail
            self.seen = []

        def run(self, image):
            self.seen.append((self.ocr.use_scanner, self.do_deskew))
            if self.fail:
                raise RuntimeError("inference boom")
            return {
                "text": "ok", "lines": [], "words": [],
                "page": {"width": image.size[0], "height": image.size[1]},
                "preprocessing": {"quarter_turns": 0, "orientation_confidence": None,
                                  "deskew_degrees": 0.0, "flip_check": None},
                "models": {"detector": "pretrained", "recogniser": "finetuned",
                           "handwriting": "/abs/secret/path/handwriting_v1"},
                "seconds": 0.01,
            }

    sc = StubScanner(initial_scanner, initial_deskew, fail=False)
    monkeypatch.setattr(api, "_pipeline", sc)
    im = Image.new("RGB", (40, 30), "white")
    api.read_page(im, use_scanner=not initial_scanner, deskew=not initial_deskew)
    assert sc.ocr.use_scanner is initial_scanner
    assert sc.do_deskew is initial_deskew

    sc.fail = True
    with pytest.raises(RuntimeError, match="inference boom"):
        api.read_page(im, use_scanner=not initial_scanner, deskew=not initial_deskew)
    assert sc.ocr.use_scanner is initial_scanner
    assert sc.do_deskew is initial_deskew


def test_api_line_propagates_script_known_and_review_fields_and_sanitizes_model_paths():
    pytest.importorskip("flask")
    from ocr_scanner import api

    v1_ln = api._line({"text": "Total 12.50", "box": [0, 0, 50, 12], "confidence": 0.9})
    assert v1_ln["script"] == "printed" and v1_ln["script_known"] is False

    v2_ln = api._line({
        "text": "193.00", "box": [0, 0, 50, 12], "confidence": 0.5027,
        "script": "printed", "script_known": True, "confirm_numbers": True,
        "min_number_confidence": 0.5027, "confirm_reasons": ["numbers_disagree", "low_number_confidence"],
        "numbers_disagree": True, "handwriting_text": "195.00", "handwriting_confidence": 0.5341,
    })
    assert v2_ln["script_known"] is True
    assert v2_ln["numbers_disagree"] is True
    assert v2_ln["confirm_reasons"] == ["numbers_disagree", "low_number_confidence"]
    assert v2_ln["handwriting_text"] == "195.00"

    sanitized = api._public_models({"detector": "pretrained", "handwriting": "/home/user/models/handwriting_v1"})
    assert sanitized["handwriting"] == "local:handwriting_v1"


# ---------------------------------------------------------------- F-12 / B-11 / B-12: CLI preflight, v1 parity & quiet

def test_cli_preflight_errors_without_truncating_existing_output(tmp_path, capsys):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (60, 40), "white").save(img_path)
    existing = tmp_path / "keep.json"
    existing.write_text('{"keep": true}')

    # 1. Directory input -> specific error, exit 2
    rc = cli.read_main([str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 2 and "directory" in err.lower()

    # 2. Missing file -> exit 2
    rc = cli.read_main([str(tmp_path / "missing.png")])
    assert rc == 2 and "no such file" in capsys.readouterr().err.lower()

    # 3. Nonexistent --model-root -> exit 2, existing output untouched
    rc = cli.read_main([str(img_path), "--model-root", str(tmp_path / "no_models"), "--json", str(existing)])
    assert rc == 2 and "model-root" in capsys.readouterr().err.lower()
    assert existing.read_text() == '{"keep": true}'

    # 4. Invalid --json parent directory -> exit 2 before loading models
    rc = cli.read_main([str(img_path), "--json", str(tmp_path / "no_dir" / "out.json")])
    assert rc == 2 and "parent directory" in capsys.readouterr().err.lower()

    # 5. --text pointing at an existing directory -> exit 2
    rc = cli.read_main([str(img_path), "--text", str(tmp_path)])
    assert rc == 2 and "directory" in capsys.readouterr().err.lower()


def test_cli_v1_json_has_confidences_preprocessing_and_script_known(monkeypatch, tmp_path, capsys):
    img_path = tmp_path / "p.png"
    Image.new("RGB", (80, 40), "white").save(img_path)

    class StubV1:
        def run(self, image):
            return {
                "text": "Dose 5 mg",
                "lines": [{"text": "Dose 5 mg", "words": [0, 1, 2], "box": [0, 0, 70, 20], "confidence": 0.91}],
                "words": [{"text": "Dose", "confidence": 0.9, "box": [0, 0, 20, 20], "line": 0}],
                "page": {"width": 80, "height": 40, "is_scanner_crop": False},
                "source": {"width": 80, "height": 40},
                "scanner": {"used": False, "reason": "disabled"},
                "models": {"detector": "pretrained", "recogniser": "finetuned"},
                "seconds": 0.01,
            }

    monkeypatch.setattr(cli, "build_reader", lambda **kw: (StubV1(), "v1", ""))
    rc = cli.read_main([str(img_path), "--v1", "--json", "-", "--quiet"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)
    assert data["pipeline"] == "v1"
    assert data["confidences"] == [0.91]
    assert data["preprocessing"] == {
        "quarter_turns": 0, "orientation_confidence": None, "deskew_degrees": 0.0, "flip_check": None
    }
    assert data["lines"][0]["script_known"] is False
    assert data["lines"][0]["confirm_numbers"] is True


def test_status_endpoint_and_import_stay_torch_doctr_transformers_free():
    code = (
        "import sys\n"
        "import ocr_scanner\n"
        "from ocr_scanner import server\n"
        "c = server.create_app().test_client()\n"
        "assert c.get('/api/ocr/status').status_code == 200\n"
        "bad = [m for m in ('torch', 'doctr', 'transformers') if m in sys.modules]\n"
        "print(bad)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.stdout.strip().splitlines()[-1] == "[]"
