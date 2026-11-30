"""End to end with the real bundled models: the sample images, the command line, no download, no cache,
and the installed package used from outside this repository. These load the models (about 10 s)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("doctr")

import ocr_scanner  # noqa: E402
from ocr_scanner.cli import read_image  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(os.path.abspath(ocr_scanner.__file__)), "samples")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW = ocr_scanner.has_handwriting()
needs_hw = pytest.mark.skipif(not HW, reason="the [handwriting] extra (transformers) is not installed")


def sample(name: str) -> str:
    return os.path.join(SAMPLES, name)


def _env(**extra) -> dict:
    """The environment for a child process that finds the same ocr_scanner as this one."""
    env = dict(os.environ)
    src = os.path.join(REPO, "src")
    if os.path.dirname(os.path.dirname(os.path.abspath(ocr_scanner.__file__))) == src:
        env["PYTHONPATH"] = src  # not installed: the tests run against src/
    env.update(extra)
    return env


@pytest.fixture(scope="module")
def v2():
    if not HW:
        pytest.skip("the [handwriting] extra (transformers) is not installed")
    return ocr_scanner.Scanner()


@pytest.fixture(scope="module")
def v1():
    return ocr_scanner.OcrPipeline.load()


# ---------------------------------------------------------------- the bundled samples

def test_printed_receipt(v2):
    r = v2.run(read_image(sample("printed_receipt.png")))
    text = r["text"].upper()
    for word in ("CLINIC", "PHARMACY", "PARACETAMOL", "TOTAL", "12.50"):
        assert word in text, r["text"]
    assert len(r["lines"]) == 3 and all(ln["script"] == "printed" for ln in r["lines"])
    assert [ln["has_numbers"] for ln in r["lines"]] == [False, True, True]
    for w in r["words"]:
        assert 0.0 <= w["confidence"] <= 1.0 and len(w["box"]) == 4 and 0 <= w["line"] < len(r["lines"])


def test_a_page_turned_by_90_degrees_is_turned_back(v2, v1):
    r = v2.run(read_image(sample("turned_page.png")))
    assert r["preprocessing"]["quarter_turns"] in (1, 3)
    text = r["text"].upper()
    for word in ("QUICK", "BROWN", "BLOOD", "PRESSURE", "120/80"):
        assert word in text, r["text"]
    assert "QUICK" not in v1.run(read_image(sample("turned_page.png")))["text"].upper()  # v1 cannot


def test_handwriting_goes_to_the_handwriting_reader(v2):
    r = v2.run(read_image(sample("handwriting_note.png")))
    assert [ln["script"] for ln in r["lines"]] == ["handwritten", "handwritten"]
    text = r["text"].lower()
    assert "call the bank about the loan" in text and "notes for" in text, r["text"]
    assert all(ln["handwriting_text"] for ln in r["lines"])


def test_photo_of_a_page_finds_the_page_and_reads_it(v2):
    r = v2.run(read_image(sample("photo_page.jpg")))
    assert r["scanner"]["page_found"] is True and r["scanner"]["confidence"] >= 0.6
    true = [[230, 160], [1210, 220], [1160, 900], [190, 850]]  # where make_samples put the page
    assert max(abs(a - b) for p, q in zip(r["scanner"]["corners"], true) for a, b in zip(p, q)) < 15
    text = r["text"].upper()
    for word in ("DISCHARGE", "SUMMARY", "AMLODIPINE", "5 MG", "WEEKS", "HOSPITAL"):
        assert word in text, r["text"]


def test_scan_returns_text_and_one_confidence_per_line():
    if not HW:
        pytest.skip("scan() uses the v2 Scanner")
    text, conf = ocr_scanner.scan(sample("printed_receipt.png"))
    assert len(conf) == len(text.splitlines()) == 3 and all(0 <= c <= 1 for c in conf)


def test_the_v1_pipeline_reads_printed_text(v1):
    r = v1.run(read_image(sample("photo_page.jpg")))
    assert "AMLODIPINE" in r["text"].upper() and r["models"] == {"detector": "pretrained", "recogniser": "finetuned"}


# ---------------------------------------------------------------- the command line

def _cli(*args, cwd, env=None, timeout=600):
    return subprocess.run([sys.executable, "-m", "ocr_scanner", *args], cwd=cwd, env=env or _env(),
                          capture_output=True, text=True, timeout=timeout)


def test_cli_writes_text_and_json(tmp_path):
    out = tmp_path / "r.json"
    r = _cli(sample("photo_page.jpg"), "--json", str(out), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "AMLODIPINE 5 MG DAILY" in r.stdout
    res = json.loads(out.read_text())
    assert res["pipeline"] == ("v2" if HW else "v1") and res["text"] == r.stdout.rstrip("\n")
    assert {"text", "lines", "words", "page", "scanner", "models", "seconds", "image"} <= set(res)
    assert {"text", "box", "confidence", "low_confidence", "confirm_numbers", "has_numbers", "script"} <= set(res["lines"][0])


def test_cli_options_and_v1(tmp_path):
    r = _cli(sample("printed_receipt.png"), "--no-scanner", "--no-handwriting", "--v1", "--json", "-", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    assert res["pipeline"] == "v1" and res["scanner"]["used"] is False and "TOTAL 12.50" in res["text"]
    assert res["lines"][2]["confirm_numbers"] is True  # v1 cannot tell print from handwriting: any number counts
    assert "check these numbers" in r.stderr


def test_cli_refuses_a_missing_or_unreadable_file(tmp_path):
    assert _cli(str(tmp_path / "nope.png"), cwd=tmp_path).returncode == 2
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    r = _cli(str(bad), cwd=tmp_path)
    assert r.returncode == 2 and "cannot read" in r.stderr


def test_cli_v1_and_v2_results_have_the_same_keys(tmp_path):
    if not HW:
        pytest.skip("needs the v2 pipeline")
    out = {}
    for name, extra in (("v2", []), ("v1", ["--v1"])):
        r = _cli(sample("printed_receipt.png"), "--json", "-", "--quiet", *extra, cwd=tmp_path)
        assert r.returncode == 0, r.stderr
        out[name] = json.loads(r.stdout)  # stdout holds only the JSON
    assert set(out["v1"]) == set(out["v2"])
    assert out["v1"]["confidences"] == [ln["confidence"] for ln in out["v1"]["lines"]]
    assert set(out["v1"]["preprocessing"]) <= set(out["v2"]["preprocessing"])
    core = {"text", "box", "confidence", "low_confidence", "confirm_numbers", "has_numbers", "script", "words"}
    assert all(core <= set(ln) for v in out.values() for ln in v["lines"])


def test_cli_falls_back_to_v1_with_the_same_keys(monkeypatch, capsys):
    import ocr_scanner as pkg
    from ocr_scanner import cli
    monkeypatch.setattr(pkg, "has_handwriting", lambda: False)
    assert cli.main([sample("printed_receipt.png"), "--json", "-"]) == 0
    captured = capsys.readouterr()
    res = json.loads(captured.out)
    assert res["pipeline"] == "v1" and "transformers is not installed" in captured.err
    assert res["preprocessing"]["quarter_turns"] == 0 and len(res["confidences"]) == len(res["lines"])


def test_cli_refuses_a_directory(tmp_path):
    r = _cli(str(tmp_path), cwd=tmp_path)
    assert r.returncode == 2 and "is a directory" in r.stderr and r.stdout == ""


def test_coordinates_of_a_turned_and_downscaled_page(v2):
    """A page turned 90 degrees and 3000 px long: "source" is the upright page before the working downscale
    (3000 x 1260), "page" and the boxes are the working page (long side 2400), and each word's source_quad is
    its box scaled back to the source frame. Known point: "BLOOD" starts the third line, drawn at x = 60 and
    y = 270 on the 1000 x 420 page, so near x = 180 and y = 810 at three times the size."""
    from PIL import Image
    im = read_image(sample("turned_page.png"))  # 420 x 1000, text running upwards
    big = im.resize((im.width * 3, im.height * 3), Image.BICUBIC)
    r = v2.run(big)
    assert r["preprocessing"]["quarter_turns"] in (1, 3) and r["scanner"]["used"] is False
    assert r["source"] == {"width": 3000, "height": 1260}
    assert (r["page"]["width"], r["page"]["height"]) == (2400, 1008)
    s = 2400 / 3000
    for w in r["words"]:
        x0, y0, x1, y1 = w["box"]
        assert 0 <= x0 < x1 <= 2400 and 0 <= y0 < y1 <= 1008
        q = w["source_quad"]
        assert all(0 <= x <= 3000 and 0 <= y <= 1260 for x, y in q)
        assert q[0] == pytest.approx([x0 / s, y0 / s], abs=0.2) and q[2] == pytest.approx([x1 / s, y1 / s], abs=0.2)
    blood = next(w for w in r["words"] if w["text"] == "BLOOD")
    (bx, by), (_, by1) = blood["source_quad"][0], blood["source_quad"][2]
    assert 150 <= bx <= 230 and 780 <= by <= 880 and by1 > 880


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "MPO"])
def test_a_multiline_receipt_reads_in_every_accepted_format(v2, tmp_path, fmt):
    from PIL import Image
    im = read_image(sample("printed_receipt.png")).convert("RGB")
    path = tmp_path / f"receipt.{fmt.lower()}"
    kw = {"quality": 95} if fmt in ("JPEG", "WEBP", "MPO") else {}
    if fmt == "MPO":  # a phone's multi-picture JPEG: two frames, the first one is read
        kw.update(save_all=True, append_images=[im.rotate(180)])
    im.save(path, fmt, **kw)
    with Image.open(path) as f:
        assert f.format == fmt
    text = v2.run(read_image(str(path)))["text"].upper()
    for word in ("CLINIC", "PHARMACY", "PARACETAMOL", "TOTAL"):
        assert word in text, (fmt, text)


def test_a_sparse_single_line_reads_with_orientation_off():
    """Characterisation, not a fix: on a 320 x 140 image with one printed line the orientation classifier
    sometimes turns the page 90 degrees (12 of 40 such images here), and the line is then lost. Turning the
    step off (Scanner(orientation=False)) reads it. Only the switched-off reading is checked; the default
    output is not frozen, and the thresholds are not tuned on this."""
    if not HW:
        pytest.skip("needs the v2 pipeline")
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (320, 140), "white")
    ImageDraw.Draw(im).text((10, 55), "Amoxicillin 250 mg", fill="black", font=ImageFont.load_default(size=28))
    r = ocr_scanner.Scanner(orientation=False).run(im)
    assert "Amoxicillin" in r["text"] and r["preprocessing"]["quarter_turns"] == 0


def test_the_bundled_handwriting_reader_reads_an_rgba_line_without_prep():
    if not HW:
        pytest.skip("needs the [handwriting] extra")
    import numpy as np
    from PIL import Image
    from ocr_scanner.handwriting import HandwritingReader
    page = np.asarray(read_image(sample("handwriting_note.png")).convert("RGB"))
    line = page[185:275, 35:730]  # "call the bank about the loan"
    rgba = Image.fromarray(np.dstack([line, np.full(line.shape[:2], 255, np.uint8)]), "RGBA")
    reader = HandwritingReader()
    (text, conf), = reader.read([rgba], prep=False)
    (text_prep, _), = reader.read([rgba])
    assert "bank" in text.lower() and 0 < conf <= 1 and "bank" in text_prep.lower()


# ---------------------------------------------------------------- no download, no cache

def test_runs_with_an_empty_home_and_no_network(tmp_path):
    """HOME and every cache folder point at an empty directory and the network is unreachable (a dead
    proxy): the bundled weights are all that is needed, and nothing is written to a cache."""
    home = tmp_path / "home"
    home.mkdir()
    env = _env(HOME=str(home), XDG_CACHE_HOME=str(home / ".cache"), DOCTR_CACHE_DIR=str(home / ".cache" / "doctr"),
               HF_HOME=str(home / ".cache" / "huggingface"), TORCH_HOME=str(home / ".cache" / "torch"),
               HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", http_proxy="http://127.0.0.1:9",
               https_proxy="http://127.0.0.1:9", NO_PROXY="", no_proxy="")
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OCR_MODEL_ROOT"):
        env.pop(k, None)
    r = _cli(sample("handwriting_note.png"), cwd=tmp_path, env=env)
    assert r.returncode == 0, r.stderr
    assert "call the bank about the loan" in r.stdout.lower()
    weights = [os.path.join(d, n) for d, _, names in os.walk(home) for n in names
               if n.endswith((".pt", ".pth", ".safetensors", ".bin", ".joblib"))]
    assert weights == []


# A child process that records every outbound connection attempt (and refuses it), then runs some code.
_NO_NET = """
import json, socket, sys
attempts = []
def refuse(self, address, *a, **k):
    attempts.append(repr(address))
    raise OSError("network blocked by the test")
socket.socket.connect = refuse
socket.socket.connect_ex = refuse
socket.create_connection = lambda address, *a, **k: refuse(None, address)
def no_lookup(host, *a, **k):
    attempts.append(repr(host))
    raise socket.gaierror("name lookup blocked by the test")
socket.getaddrinfo = no_lookup
try:
    exec(compile(sys.argv[1], "<test>", "exec"))
finally:
    print("ATTEMPTS=" + json.dumps(attempts))
"""


def _offline_env(home):
    env = _env(HOME=str(home), XDG_CACHE_HOME=str(home / ".cache"), DOCTR_CACHE_DIR=str(home / ".cache" / "doctr"),
               HF_HOME=str(home / ".cache" / "huggingface"), TORCH_HOME=str(home / ".cache" / "torch"))
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OCR_MODEL_ROOT"):
        env.pop(k, None)
    return env


def _run_offline(code, tmp_path):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, "-c", _NO_NET, code], cwd=tmp_path, env=_offline_env(home),
                       capture_output=True, text=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("ATTEMPTS=")]
    attempts = json.loads(line[-1][len("ATTEMPTS="):]) if line else None
    cached = [os.path.join(d, n) for d, _, names in os.walk(home) for n in names]
    return r, attempts, cached


def test_the_scanner_and_cli_make_no_connection_and_write_no_cache(tmp_path):
    """Fresh process, empty HOME and caches, every socket connection refused and recorded: the default
    Scanner and the command line read with the bundled files only."""
    code = ("from ocr_scanner import Scanner\nfrom ocr_scanner.cli import read_image, main\n"
            f"r = Scanner().run(read_image({sample('handwriting_note.png')!r}))\n"
            "assert 'call the bank about the loan' in r['text'].lower(), r['text']\n"
            f"assert main([{sample('printed_receipt.png')!r}, '--quiet']) == 0\n")
    r, attempts, cached = _run_offline(code, tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    assert attempts == [] and cached == []
    assert "TOTAL 12.50" in r.stdout


@pytest.mark.parametrize("layout", ["empty", "partial_handwriting"])
def test_a_missing_model_fails_clearly_without_a_download(tmp_path, layout):
    """A model root without the needed files: Scanner, the handwriting loader and the command line fail
    with FileNotFoundError / exit 2 and a clear message, and never try the network."""
    root = tmp_path / "models_here"
    root.mkdir()
    if layout == "partial_handwriting":  # everything but a usable handwriting folder
        import shutil
        shutil.copytree(os.path.join(os.path.dirname(ocr_scanner.__file__), "weights"), root, dirs_exist_ok=True)
        os.remove(root / "checkpoints" / "handwriting_v1" / "config.json")
    code = ("import ocr_scanner\nfrom ocr_scanner.handwriting import HandwritingReader\nfrom ocr_scanner.cli import main\n"
            "try:\n"
            f"    HandwritingReader(model_root={str(root)!r}); raise SystemExit('no error')\n"
            "except FileNotFoundError as e:\n    print('HW:', e)\n"
            "try:\n"
            f"    ocr_scanner.Scanner(model_root={str(root)!r}); raise SystemExit('no error')\n"
            "except FileNotFoundError as e:\n    print('SCANNER:', e)\n"
            f"print('CLI:', main([{sample('printed_receipt.png')!r}, '--model-root', {str(root)!r}]))\n")
    r, attempts, cached = _run_offline(code, tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    assert attempts == [] and cached == []
    out = r.stdout
    assert "HW:" in out and "config.json" in out.split("HW:")[1].splitlines()[0]
    assert "SCANNER:" in out and "CLI: 2" in out and "ocr-scanner: error:" in r.stderr


# ---------------------------------------------------------------- the installed package, from elsewhere

def test_the_installed_package_works_from_outside_the_repository(tmp_path):
    """Run from an unrelated folder with a clean environment (no PYTHONPATH): only an installed package
    can be found there. Skipped when the tests run against src/ without `pip install`."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "OCR_MODEL_ROOT")}
    probe = subprocess.run([sys.executable, "-c", "import ocr_scanner, os; print(os.path.abspath(ocr_scanner.__file__))"],
                           cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    if probe.returncode != 0:
        pytest.skip("ocr_scanner is not installed (pip install .)")
    where = probe.stdout.strip()
    if where.startswith(REPO + os.sep):
        pytest.skip("an editable install (pip install -e .) resolves to this checkout; install the wheel to test this")
    assert not where.startswith(REPO + os.sep), where  # the installed copy, not this checkout
    weights = os.path.join(os.path.dirname(where), "weights", "MANIFEST.json")
    assert os.path.exists(weights)
    r = subprocess.run(["ocr-scanner" if os.name != "nt" else "ocr-scanner.exe", sample("printed_receipt.png"),
                        "--quiet"], cwd=tmp_path, env={**env, "PATH": os.path.dirname(sys.executable) + os.pathsep
                                                      + env.get("PATH", "")},
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert "TOTAL 12.50" in r.stdout


def test_without_transformers_the_command_falls_back_to_v1(monkeypatch):
    import ocr_scanner as pkg
    from ocr_scanner import cli
    monkeypatch.setattr(pkg, "has_handwriting", lambda: False)
    reader, pipeline, note = cli.build_reader(deskew=True)
    assert pipeline == "v1" and "transformers is not installed" in note and "--deskew" in note
    assert isinstance(reader, pkg.OcrPipeline)
    _, pipeline, _ = cli.build_reader(handwriting=False, force_v1=False)
    assert pipeline == "v2"  # without handwriting v2 needs no transformers
