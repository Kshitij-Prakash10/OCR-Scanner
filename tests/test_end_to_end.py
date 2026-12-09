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


# ---------------------------------------------------------------- the installed package, from elsewhere

def _is_editable_for_repo(direct_url_text: str | None, repo: str = REPO) -> bool:
    """True only for a PEP 610 editable install whose direct_url.json file:// URL resolves to `repo`."""
    if not direct_url_text:
        return False
    try:
        data = json.loads(direct_url_text)
    except (TypeError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    dir_info = data.get("dir_info")
    if not isinstance(dir_info, dict) or dir_info.get("editable") is not True:
        return False
    url = data.get("url")
    if not isinstance(url, str) or not url:
        return False
    from urllib.parse import urlparse
    from urllib.request import url2pathname
    parsed = urlparse(url)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return False
    target = os.path.realpath(url2pathname(parsed.path))
    return target == os.path.realpath(repo)


def _installed_location_ok(where: str, direct_url_text: str | None, repo: str = REPO) -> bool:
    """A wheel install must live outside `repo`; a verified PEP 610 editable install of `repo`
    legitimately resolves to `<repo>/src/ocr_scanner/__init__.py`."""
    real_where = os.path.realpath(where)
    real_repo = os.path.realpath(repo)
    in_repo = real_where == real_repo or real_where.startswith(real_repo + os.sep)
    if not in_repo:
        return True
    if not _is_editable_for_repo(direct_url_text, real_repo):
        return False
    expected = os.path.realpath(os.path.join(real_repo, "src", "ocr_scanner", "__init__.py"))
    return real_where == expected


def test_the_installed_package_works_from_outside_the_repository(tmp_path):
    """Run from an unrelated folder with a clean environment (no PYTHONPATH): only an installed package
    can be found there. Skipped when the tests run against src/ without `pip install`."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "OCR_MODEL_ROOT")}
    probe_code = (
        "import importlib.metadata as md, json, os, ocr_scanner\n"
        "try:\n"
        "    direct_url = md.distribution('ocr-scanner').read_text('direct_url.json')\n"
        "except Exception:\n"
        "    direct_url = None\n"
        "print(json.dumps({'where': os.path.abspath(ocr_scanner.__file__), 'direct_url': direct_url}))\n"
    )
    probe = subprocess.run([sys.executable, "-c", probe_code],
                           cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    if probe.returncode != 0:
        pytest.skip("ocr_scanner is not installed (pip install .)")
    info = json.loads(probe.stdout.strip().splitlines()[-1])
    where = info["where"]
    assert _installed_location_ok(where, info["direct_url"], REPO), info  # installed wheel or verified editable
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
