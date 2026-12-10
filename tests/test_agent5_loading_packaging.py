"""Tests for Work Package 5: local-only model loading, explicit weights_only=True, status/selection
alignment, dual-failure v2 retry recovery, scanner model fallback, Python >=3.12 metadata, MANIFEST.in,
tools/make_manifest.py --check, and PEP 610 editable-vs-wheel verification."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tomllib
import types

import pytest
from PIL import Image

from ocr_scanner import common

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_make_manifest():
    path = os.path.join(REPO, "tools", "make_manifest.py")
    spec = importlib.util.spec_from_file_location("make_manifest", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png_bytes(size=(80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- Section 2: local-only loading & weights_only=True

def test_load_orient_rejects_missing_or_directory_before_doctr_init(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("doctr")
    from doctr.models import classification
    from ocr_scanner import orientation as O

    def forbidden(*a, **kw):
        raise AssertionError("docTR orientation architecture must not be constructed when ckpt is missing")

    monkeypatch.setattr(classification, O.ORIENT_ARCH, forbidden)
    for bad in (None, "", str(tmp_path / "missing.pt"), str(tmp_path)):
        with pytest.raises(FileNotFoundError, match="orientation checkpoint not found"):
            O.load_orient(bad)


def test_all_five_bundled_pt_checkpoints_load_with_explicit_weights_only_true(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("doctr")
    from doctr.models import classification
    from ocr_scanner import models, orientation, scriptclf

    # Even if TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 is set in the environment, explicit weights_only=True overrides it.
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    monkeypatch.setenv("DOCTR_CACHE_DIR", str(tmp_path))

    seen_loads: list[tuple[str, object]] = []
    real_torch_load = torch.load

    def spy_load(f, *args, **kwargs):
        seen_loads.append((str(f), kwargs.get("weights_only")))
        return real_torch_load(f, *args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)

    orient_calls: list[dict] = []
    real_orient_ctor = getattr(classification, orientation.ORIENT_ARCH)

    def spy_orient_ctor(*args, **kwargs):
        orient_calls.append(dict(kwargs))
        return real_orient_ctor(*args, **kwargs)

    monkeypatch.setattr(classification, orientation.ORIENT_ARCH, spy_orient_ctor)

    m_det = models.load_det()
    m_rec_pre = models.load_rec()
    m_rec_ft = models.load_rec(ckpt=models.REC_CKPT)
    m_orient = orientation.load_orient()
    m_clf = scriptclf.load_clf()

    assert m_det is not None and m_rec_pre is not None and m_rec_ft is not None
    assert m_orient is not None and m_clf is not None
    assert orient_calls == [{"pretrained": False, "pretrained_backbone": False}]
    assert len(seen_loads) == 5
    assert all(flag is True for _, flag in seen_loads), seen_loads
    loaded_paths = {p for p, _ in seen_loads}
    assert loaded_paths == {
        common.DET_PRETRAINED,
        common.REC_PRETRAINED,
        common.REC_CKPT,
        orientation.ORIENT_CKPT,
        scriptclf.CKPT,
    }


def test_scriptclf_and_models_raise_filenotfound_on_missing_or_dir(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("doctr")
    from ocr_scanner import models, scriptclf

    for bad in ("", str(tmp_path / "nope.pt"), str(tmp_path)):
        with pytest.raises(FileNotFoundError):
            scriptclf.load_clf(bad)
    for bad in (str(tmp_path / "nope.pt"), str(tmp_path)):
        with pytest.raises(FileNotFoundError):
            models.load_det(ckpt=bad)
        with pytest.raises(FileNotFoundError):
            models.load_rec(ckpt=bad)


def test_handwriting_reader_enforces_local_only_on_implicit_path_and_preserves_explicit_hub(monkeypatch, tmp_path):
    import inspect
    pytest.importorskip("torch")
    from ocr_scanner import handwriting as H

    sig = inspect.signature(H.HandwritingReader.__init__)
    assert sig.parameters["local_only"].default is True

    calls: list[tuple[str, str, dict]] = []

    class FakeProc:
        @classmethod
        def from_pretrained(cls, path, **kw):
            calls.append(("proc", path, dict(kw)))
            return cls()

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path, **kw):
            calls.append(("model", path, dict(kw)))
            return cls()

        def eval(self):
            return self

    fake_tf = types.ModuleType("transformers")
    fake_tf.TrOCRProcessor = FakeProc
    fake_tf.VisionEncoderDecoderModel = FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # 1. Missing config.json on implicit path -> FileNotFoundError before from_pretrained, even with local_only=False.
    with pytest.raises(FileNotFoundError, match="handwriting checkpoint not found"):
        H.HandwritingReader(model_root=str(tmp_path / "missing"), local_only=False)
    assert calls == []

    # Directory named config.json -> also rejected before from_pretrained.
    bad_root = tmp_path / "dir_cfg"
    (bad_root / "checkpoints" / "handwriting_v1" / "config.json").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="handwriting checkpoint not found"):
        H.HandwritingReader(model_root=str(bad_root))
    assert calls == []

    # 2. Valid config.json on implicit path forces local_files_only=True even if local_only=False was passed!
    ok_root = tmp_path / "ok_root"
    hw_dir = ok_root / "checkpoints" / "handwriting_v1"
    hw_dir.mkdir(parents=True)
    (hw_dir / "config.json").write_text("{}")
    reader = H.HandwritingReader(model_root=str(ok_root), local_only=False)
    assert reader.name == str(hw_dir)
    assert len(calls) == 2
    assert all(path == str(hw_dir) and kw["local_files_only"] is True and "revision" not in kw
               for _, path, kw in calls)

    # 3. Explicit path_or_name defaults to local_files_only=True.
    calls.clear()
    H.HandwritingReader(H.HW_NAME)
    assert all(path == H.HW_NAME and kw["local_files_only"] is True and kw["revision"] == H.HW_REVISION
               for _, path, kw in calls)

    # 4. Explicit path_or_name + revision with explicit local_only=False preserves intentional Hub loading.
    calls.clear()
    r_hub = H.HandwritingReader("org/custom-trocr", revision="abc1234", local_only=False)
    assert r_hub.name == "org/custom-trocr"
    assert all(path == "org/custom-trocr" and kw["local_files_only"] is False and kw["revision"] == "abc1234"
               for _, path, kw in calls)


def test_subprocess_missing_and_partial_checkpoints_make_zero_outbound_calls(tmp_path):
    """Fresh subprocess with temporary HOME, empty caches, dead proxy, and blocked socket.connect."""
    pytest.importorskip("torch")
    pytest.importorskip("doctr")
    pytest.importorskip("transformers")

    home = tmp_path / "home"
    home.mkdir()
    partial_root = tmp_path / "partial_root"
    partial_hw = partial_root / "checkpoints" / "handwriting_v1"
    partial_hw.mkdir(parents=True)
    # Copy real config.json only (no tokenizer, no model weights) to simulate a partial checkpoint folder.
    real_cfg = os.path.join(common.WEIGHTS_DIR, "checkpoints", "handwriting_v1", "config.json")
    with open(real_cfg, "rb") as src:
        (partial_hw / "config.json").write_bytes(src.read())

    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()

    script = f"""
import socket, pytest
def _blocked(*a, **k):
    raise AssertionError(f"outbound network connection attempted: {{a}}")
socket.socket.connect = _blocked
socket.create_connection = _blocked

from ocr_scanner import orientation, handwriting

# 1. Missing orientation checkpoint raises FileNotFoundError offline
try:
    orientation.load_orient({str(empty_root / "missing_orient.pt")!r})
except FileNotFoundError:
    pass
else:
    raise AssertionError("expected FileNotFoundError for missing orientation.pt")

# 2. Missing handwriting config.json raises FileNotFoundError offline
try:
    handwriting.HandwritingReader(model_root={str(empty_root)!r}, local_only=False)
except FileNotFoundError:
    pass
else:
    raise AssertionError("expected FileNotFoundError for missing handwriting config.json")

# 3. Partial handwriting dir (config.json only, missing weights/tokenizer) fails locally even if local_only=False
try:
    handwriting.HandwritingReader(model_root={str(partial_root)!r}, local_only=False)
except Exception as err:
    assert not isinstance(err, AssertionError), err
else:
    raise AssertionError("expected local load failure on partial handwriting directory")

print("OFFLINE_GUARD_OK")
"""
    env = {
        **os.environ,
        "PYTHONPATH": os.path.join(REPO, "src"),
        "HOME": str(home),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "DOCTR_CACHE_DIR": str(home / ".cache" / "doctr"),
        "HF_HOME": str(home / ".cache" / "huggingface"),
        "TORCH_HOME": str(home / ".cache" / "torch"),
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "http_proxy": "http://127.0.0.1:9",
        "https_proxy": "http://127.0.0.1:9",
        "NO_PROXY": "",
        "no_proxy": "",
    }
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OCR_MODEL_ROOT"):
        env.pop(k, None)

    res = subprocess.run([sys.executable, "-c", script], cwd=str(tmp_path), env=env,
                         capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "OFFLINE_GUARD_OK" in res.stdout


# ---------------------------------------------------------------- Section 3 & F-13: status, selection & recovery

@pytest.mark.parametrize("stage", ["detector", "recogniser"])
def test_four_weight_cases_aligned_across_api_and_pipeline(monkeypatch, tmp_path, stage):
    """Test all 4 cases per stage:
    1. valid fine-tuned only
    2. 1-byte fine-tuned + usable pretrained
    3. both absent / short (1 byte)
    4. forced weights='pretrained' when both exist
    """
    pytest.importorskip("torch")
    pytest.importorskip("flask")
    from ocr_scanner import api, models, pipeline

    assert api.MIN_WEIGHTS_BYTES == models.MIN_WEIGHTS_BYTES == 1024
    other = "recogniser" if stage == "detector" else "detector"

    def make_layout(case_name: str, ft_bytes: int | None, pre_bytes: int | None,
                    other_ft_bytes: int | None = 1024, other_pre_bytes: int | None = 1024):
        root = tmp_path / f"{stage}_{case_name}"
        ocr_dir = root / "models" / "ocr"
        doctr_dir = root / "models" / "doctr"
        ocr_dir.mkdir(parents=True)
        doctr_dir.mkdir(parents=True)
        paths = common.model_files(str(root))

        def write_opt(p: str, n: int | None):
            if n is not None:
                with open(p, "wb") as f:
                    f.write(b"w" * n)

        write_opt(paths[stage], ft_bytes)
        write_opt(paths[f"{stage}_pretrained"], pre_bytes)
        write_opt(paths[other], other_ft_bytes)
        write_opt(paths[f"{other}_pretrained"], other_pre_bytes)

        monkeypatch.setattr(api, "PACKAGES", ("json",))
        monkeypatch.setattr(api, "DET_CKPT", paths["detector"])
        monkeypatch.setattr(api, "REC_CKPT", paths["recogniser"])
        monkeypatch.setattr(api, "DET_PRETRAINED", paths["detector_pretrained"])
        monkeypatch.setattr(api, "REC_PRETRAINED", paths["recogniser_pretrained"])
        return root, paths

    seen = {}
    monkeypatch.setattr(
        models, "load_det",
        lambda ckpt=None, pretrained=None: (
            models._pretrained_file(pretrained) if not ckpt else (
                (_ for _ in ()).throw(FileNotFoundError(ckpt)) if not os.path.isfile(ckpt) else None
            ),
            seen.update(det=ckpt, det_pre=pretrained),
        )[-1],
    )
    monkeypatch.setattr(
        models, "load_rec",
        lambda ckpt=None, pretrained=None: (
            models._pretrained_file(pretrained) if not ckpt else (
                (_ for _ in ()).throw(FileNotFoundError(ckpt)) if not os.path.isfile(ckpt) else None
            ),
            seen.update(rec=ckpt, rec_pre=pretrained),
        )[-1],
    )
    monkeypatch.setattr(
        pipeline.OcrPipeline, "__init__",
        lambda self, d, r, use_scanner=True, name="custom", model_root=None: setattr(self, "name", name),
    )

    # Case 1: valid fine-tuned only (pretrained absent)
    root1, paths1 = make_layout("valid_ft_only", ft_bytes=1024, pre_bytes=None)
    assert api.missing_weights() == []
    assert api.model_names()[stage] == "finetuned"
    p1 = pipeline.OcrPipeline.load("finetuned", model_root=str(root1))
    assert p1.name[stage] == "finetuned"
    assert (seen["det"] if stage == "detector" else seen["rec"]) == paths1[stage]

    # Case 2: 1-byte fine-tuned + usable pretrained
    root2, paths2 = make_layout("short_ft_ok_pre", ft_bytes=1, pre_bytes=1024)
    assert api.missing_weights() == []
    assert api.model_names()[stage] == "pretrained"
    p2 = pipeline.OcrPipeline.load("finetuned", model_root=str(root2))
    assert p2.name[stage] == "pretrained"
    assert (seen["det"] if stage == "detector" else seen["rec"]) is None

    # Also check when BOTH stages have only 1-byte fine-tuned + usable pretrained:
    # api reports available + both "pretrained", OcrPipeline.load("finetuned") refuses, and api._load_v1() uses "pretrained".
    root2b, _ = make_layout("both_short_ft_ok_pre", ft_bytes=1, pre_bytes=1024,
                            other_ft_bytes=1, other_pre_bytes=1024)
    assert api.missing_weights() == []
    assert api.model_names() == {"detector": "pretrained", "recogniser": "pretrained"}
    with pytest.raises(FileNotFoundError, match="no fine-tuned checkpoint"):
        pipeline.OcrPipeline.load("finetuned", model_root=str(root2b))
    p2b = pipeline.OcrPipeline.load("pretrained", model_root=str(root2b))
    assert p2b.name == {"detector": "pretrained", "recogniser": "pretrained"}

    # Case 3: both absent / short (1-byte fine-tuned + 1-byte pretrained)
    root3, _ = make_layout("both_short", ft_bytes=1, pre_bytes=1)
    assert api.missing_weights() == [stage]
    assert api.availability()[0] is False
    with pytest.raises(FileNotFoundError):
        pipeline.OcrPipeline.load("finetuned", model_root=str(root3))
    with pytest.raises(FileNotFoundError):
        pipeline.OcrPipeline.load("pretrained", model_root=str(root3))

    # Case 4: forced weights="pretrained" when both fine-tuned and pretrained are valid
    root4, _ = make_layout("forced_pre", ft_bytes=2048, pre_bytes=2048)
    assert api.model_names()[stage] == "finetuned"
    p4 = pipeline.OcrPipeline.load("pretrained", model_root=str(root4))
    assert p4.name == {"detector": "pretrained", "recogniser": "pretrained"}
    assert seen["det"] is None and seen["rec"] is None


def test_v2_problem_validates_single_file_sharded_and_invalid_layouts(monkeypatch, tmp_path):
    pytest.importorskip("flask")
    from ocr_scanner import api

    monkeypatch.setattr(api, "_v2_error", None)
    monkeypatch.setattr(api, "V2_PACKAGES", ("json",))

    # Bundled weights pass v2_problem (sharded safetensors layout).
    assert api.v2_problem() is None

    orient = tmp_path / "orientation.pt"
    clf = tmp_path / "scriptclf.pt"
    hw_dir = tmp_path / "handwriting_v1"
    hw_dir.mkdir()
    cfg = hw_dir / "config.json"

    monkeypatch.setattr(api, "V2_FILES", {
        "orientation": str(orient),
        "printed / handwritten routing": str(clf),
        "handwriting": str(cfg),
    })

    # 1-byte orientation and routing files are rejected.
    orient.write_bytes(b"x")
    clf.write_bytes(b"x")
    cfg.write_text("{}")
    (hw_dir / "model.safetensors").write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    prob = api.v2_problem()
    assert prob is not None and "orientation" in prob and "printed / handwritten routing" in prob
    assert "handwriting" not in prob

    orient.write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    clf.write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    assert api.v2_problem() is None

    # Missing or malformed config.json
    cfg.unlink()
    assert "handwriting" in (api.v2_problem() or "")
    cfg.write_text("{not valid json")
    assert "handwriting" in (api.v2_problem() or "")
    cfg.write_text("[]")
    assert "handwriting" in (api.v2_problem() or "")
    cfg.write_text("{}")
    assert api.v2_problem() is None

    # 1-byte single-file weight fails when no valid shard index exists.
    (hw_dir / "model.safetensors").write_bytes(b"x")
    assert "handwriting" in (api.v2_problem() or "")
    (hw_dir / "model.safetensors").unlink()

    # pytorch_model.bin >= 1024 passes
    (hw_dir / "pytorch_model.bin").write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    assert api.v2_problem() is None
    (hw_dir / "pytorch_model.bin").unlink()

    # Sharded index validation: malformed, empty weight_map, missing shard, 1-byte shard, traversal shard, valid shards
    idx = hw_dir / "model.safetensors.index.json"
    idx.write_text("{bad json")
    assert "handwriting" in (api.v2_problem() or "")

    idx.write_text(json.dumps({"weight_map": {}}))
    assert "handwriting" in (api.v2_problem() or "")

    idx.write_text(json.dumps({"weight_map": {"w": ["unhashable"]}}))
    assert "handwriting" in (api.v2_problem() or "")

    # Missing shard
    idx.write_text(json.dumps({"weight_map": {"enc.w": "shard1.safetensors", "dec.w": "shard2.safetensors"}}))
    (hw_dir / "shard1.safetensors").write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    assert "handwriting" in (api.v2_problem() or "")

    # 1-byte second shard
    (hw_dir / "shard2.safetensors").write_bytes(b"x")
    assert "handwriting" in (api.v2_problem() or "")

    # Both shards >= MIN_WEIGHTS_BYTES -> valid!
    (hw_dir / "shard2.safetensors").write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    assert api.v2_problem() is None

    # Path traversal / subdirectory / self-reference in weight_map must be rejected even if target file is >= 1024B!
    sub = hw_dir / "sub"
    sub.mkdir()
    (sub / "inner.safetensors").write_bytes(b"x" * api.MIN_WEIGHTS_BYTES)
    for bad_shard in (
        "../orientation.pt",
        "sub/inner.safetensors",
        str(orient),
        "..\\orientation.pt",
        ".",
        "..",
        "config.json",
        "model.safetensors.index.json",
    ):
        idx.write_text(json.dumps({"weight_map": {"enc.w": bad_shard}}))
        assert "handwriting" in (api.v2_problem() or ""), bad_shard


def test_get_pipeline_failure_paths_and_v2_retry_with_fake_clock(monkeypatch, tmp_path):
    pytest.importorskip("flask")
    from ocr_scanner import api, server
    from tests.test_api import FakePipeline, FakeScanner, post, v1_ready, v2_ready

    monkeypatch.setattr(api, "_pipeline", None)
    monkeypatch.setattr(api, "_load_error", None)
    monkeypatch.setattr(api, "_load_error_at", 0.0)
    monkeypatch.setattr(api, "_v2_error", None)
    v1_ready(monkeypatch)
    v2_ready(monkeypatch, tmp_path)

    clock = [100.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])

    app = server.create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    # Path 1: BOTH v2 and v1 fail (e.g. transient MemoryError) -> _v2_error stays None, v2 retries after LOAD_RETRY!
    attempts = []

    def fail_v2():
        attempts.append(("v2", clock[0]))
        raise MemoryError("transient OOM in v2")

    def fail_v1():
        attempts.append(("v1", clock[0]))
        raise MemoryError("transient OOM in v1")

    monkeypatch.setattr(api, "_load_v2", fail_v2)
    monkeypatch.setattr(api, "_load_v1", fail_v1)

    r1 = post(client, _png_bytes())
    assert r1.status_code == 503 and "MemoryError" in r1.get_json()["error"]
    assert api._v2_error is None
    assert api._load_error is not None and api._load_error_at == 100.0
    assert attempts == [("v2", 100.0), ("v1", 100.0)]

    # Before LOAD_RETRY expires: status is unavailable, pipeline remains "v2", no reload attempted.
    clock[0] = 100.0 + api.LOAD_RETRY - 1.0
    st_mid = client.get("/api/ocr/status").get_json()
    assert st_mid["available"] is False and st_mid["pipeline"] == "v2"
    assert post(client, _png_bytes()).status_code == 503
    assert len(attempts) == 2

    # After LOAD_RETRY expires: v2 is retried and succeeds!
    clock[0] = 100.0 + api.LOAD_RETRY + 1.0
    monkeypatch.setattr(api, "_load_v2", lambda: attempts.append(("v2_ok", clock[0])) or FakeScanner())
    st_ready = client.get("/api/ocr/status").get_json()
    assert st_ready["available"] is True and st_ready["pipeline"] == "v2" and st_ready["loaded"] is False
    r2 = post(client, _png_bytes())
    assert r2.status_code == 200 and r2.get_json()["pipeline"] == "v2"
    assert attempts[-1] == ("v2_ok", 100.0 + api.LOAD_RETRY + 1.0)
    assert api._load_error is None and api._v2_error is None

    # Path 2: v2 fails, v1 succeeds -> _v2_error IS committed and v1 stays loaded without retrying v2.
    monkeypatch.setattr(api, "_pipeline", None)
    monkeypatch.setattr(api, "_load_error", None)
    monkeypatch.setattr(api, "_v2_error", None)
    monkeypatch.setattr(api, "_load_v2", fail_v2)
    monkeypatch.setattr(api, "_load_v1", lambda: attempts.append(("v1_ok", clock[0])) or FakePipeline())

    r3 = post(client, _png_bytes())
    assert r3.status_code == 200 and r3.get_json()["pipeline"] == "v1"
    assert api._v2_error is not None and "MemoryError" in api._v2_error
    clock[0] += api.LOAD_RETRY + 10.0
    r4 = post(client, _png_bytes())
    assert r4.status_code == 200 and r4.get_json()["pipeline"] == "v1"


def test_load_scanner_model_falls_back_from_unreadable_real_to_synthetic_in_custom_root(tmp_path):
    pytest.importorskip("torch")
    import shutil
    from ocr_scanner import pipeline

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    bad_real = models_dir / "scanner_real.joblib"
    good_syn = models_dir / "scanner.joblib"

    # Write corrupt bytes to scanner_real.joblib and copy valid bundled scanner.joblib to custom model_root.
    bad_real.write_bytes(b"corrupt-not-a-joblib-pickle")
    shutil.copyfile(os.path.join(common.WEIGHTS_DIR, "models", "scanner.joblib"), good_syn)

    bundle = pipeline.load_scanner_model(str(tmp_path))
    assert isinstance(bundle, dict) and "stage1" in bundle and "grid" in bundle


# ---------------------------------------------------------------- Section 4: packaging, manifest & editable check

def test_pyproject_requires_python_matches_installed_dependency_floor():
    path = os.path.join(REPO, "pyproject.toml")
    if not os.path.isfile(path):
        pytest.skip("source-tree pyproject.toml not present in copied wheel test directory")
    with open(path, "rb") as f:
        data = tomllib.load(f)
    proj = data["project"]
    assert proj["requires-python"] == ">=3.12"
    assert "Programming Language :: Python :: 3.12" in proj["classifiers"]
    assert "Programming Language :: Python :: 3.13" in proj["classifiers"]


def test_manifest_in_includes_test_data_and_make_manifest_tool():
    path = os.path.join(REPO, "MANIFEST.in")
    if not os.path.isfile(path):
        pytest.skip("source-tree MANIFEST.in not present in copied wheel test directory")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    assert "recursive-include tests/data *.png *.json" in text
    assert "include tools/make_manifest.py" in text
    assert os.path.isfile(os.path.join(REPO, "tests", "data", "synthetic_photo_200004.png"))
    assert os.path.isfile(os.path.join(REPO, "tests", "data", "synthetic_photo_200004.json"))
    assert os.path.isfile(os.path.join(REPO, "tools", "make_manifest.py"))


def test_make_manifest_check_mode_skip_rules_and_metrics_label(tmp_path):
    if not os.path.isfile(os.path.join(REPO, "tools", "make_manifest.py")):
        pytest.skip("source-tree tools/make_manifest.py not present in copied wheel test directory")
    mm = _load_make_manifest()

    # 1. Bundled weights pass --check and classify scanner_real_metrics.json separately from scanner_real.joblib.
    assert mm.main(["--check"]) == 0
    with open(os.path.join(common.WEIGHTS_DIR, "MANIFEST.json"), "r", encoding="utf-8") as f:
        bundled = json.load(f)["files"]
    assert len(bundled) == 26
    assert bundled["models/scanner_real_metrics.json"]["source"] != bundled["models/scanner_real.joblib"]["source"]
    assert "metrics" in bundled["models/scanner_real_metrics.json"]["source"]

    # 2. Synthetic tree: skips hidden files, hidden dirs, __pycache__, .pyc/.pyo, and verifies --check mismatches.
    w = tmp_path / "weights"
    (w / "models").mkdir(parents=True)
    (w / "models" / "scanner_real.joblib").write_bytes(b"real-model")
    (w / "models" / "scanner_real_metrics.json").write_text('{"iou": 0.95}')
    # Stray hidden/cache files that must be ignored:
    (w / ".DS_Store").write_bytes(b"junk")
    (w / "models" / ".hidden").write_bytes(b"junk")
    (w / "models" / "stale.pyc").write_bytes(b"junk")
    (w / "models" / "stale.pyo").write_bytes(b"junk")
    (w / "__pycache__").mkdir()
    (w / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"junk")
    (w / ".git_like").mkdir()
    (w / ".git_like" / "config").write_bytes(b"junk")

    assert mm.main(["--root", str(w)]) == 0
    manifest_file = w / "MANIFEST.json"
    original_manifest_bytes = manifest_file.read_bytes()
    parsed = json.loads(original_manifest_bytes)
    assert set(parsed["files"]) == {"models/scanner_real.joblib", "models/scanner_real_metrics.json"}
    assert mm.main(["--check", "--root", str(w)]) == 0

    # Tamper with a tracked file: --check must return non-zero and NOT rewrite MANIFEST.json!
    (w / "models" / "scanner_real_metrics.json").write_text('{"iou": 0.50}')
    assert mm.main(["--check", "--root", str(w)]) == 1
    assert manifest_file.read_bytes() == original_manifest_bytes

    # Restore file, add an unlisted non-hidden file: --check must return non-zero without rewriting.
    (w / "models" / "scanner_real_metrics.json").write_text('{"iou": 0.95}')
    assert mm.main(["--check", "--root", str(w)]) == 0
    (w / "models" / "extra.bin").write_bytes(b"unlisted")
    assert mm.main(["--check", "--root", str(w)]) == 1
    assert manifest_file.read_bytes() == original_manifest_bytes


def test_editable_vs_wheel_location_guard(tmp_path):
    from pathlib import Path
    from tests.test_end_to_end import _installed_location_ok, _is_editable_for_repo

    repo = tmp_path / "repo"
    pkg_init = repo / "src" / "ocr_scanner" / "__init__.py"
    pkg_init.parent.mkdir(parents=True)
    pkg_init.write_text("")
    site_init = tmp_path / "venv" / "site-packages" / "ocr_scanner" / "__init__.py"
    site_init.parent.mkdir(parents=True)
    site_init.write_text("")
    other_repo = tmp_path / "other_repo"
    other_repo.mkdir()

    repo_url = Path(os.path.realpath(repo)).as_uri()
    other_url = Path(os.path.realpath(other_repo)).as_uri()

    editable_this = json.dumps({"dir_info": {"editable": True}, "url": repo_url})
    non_editable_dir = json.dumps({"dir_info": {"editable": False}, "url": repo_url})
    wheel_archive = json.dumps({"archive_info": {"hashes": {"sha256": "deadbeef"}}, "url": f"{repo_url}/dist/pkg.whl"})
    editable_other = json.dumps({"dir_info": {"editable": True}, "url": other_url})

    assert _is_editable_for_repo(editable_this, str(repo)) is True
    assert _is_editable_for_repo(non_editable_dir, str(repo)) is False
    assert _is_editable_for_repo(wheel_archive, str(repo)) is False
    assert _is_editable_for_repo(editable_other, str(repo)) is False
    assert _is_editable_for_repo(None, str(repo)) is False
    assert _is_editable_for_repo("{bad json", str(repo)) is False

    # Installed wheel in site-packages (outside repo) -> allowed
    assert _installed_location_ok(str(site_init), None, str(repo)) is True
    assert _installed_location_ok(str(site_init), wheel_archive, str(repo)) is True
    assert _installed_location_ok(str(site_init), non_editable_dir, str(repo)) is True

    # Verified PEP 610 editable install of `repo` pointing to `<repo>/src/ocr_scanner/__init__.py` -> allowed
    assert _installed_location_ok(str(pkg_init), editable_this, str(repo)) is True

    # Shadowed non-editable wheel (where inside `repo`, but install is NOT an editable install of `repo`) -> MUST FAIL
    assert _installed_location_ok(str(pkg_init), None, str(repo)) is False
    assert _installed_location_ok(str(pkg_init), wheel_archive, str(repo)) is False
    assert _installed_location_ok(str(pkg_init), non_editable_dir, str(repo)) is False
    assert _installed_location_ok(str(pkg_init), editable_other, str(repo)) is False

    # Editable install pointing at an unexpected file inside `repo` -> rejected
    stray = repo / "ocr_scanner.py"
    stray.write_text("")
    assert _installed_location_ok(str(stray), editable_this, str(repo)) is False
