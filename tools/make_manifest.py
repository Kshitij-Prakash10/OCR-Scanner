"""Write or verify src/ocr_scanner/weights/MANIFEST.json: size and SHA-256 of every bundled model file.

    python tools/make_manifest.py          # after adding or replacing a file in weights/
    python tools/make_manifest.py --check  # verify MANIFEST.json against disk without rewriting
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "ocr_scanner", "weights")
SOURCES = {
    "models/ocr/": "printed recogniser: docTR crnn_mobilenet_v3_large fine-tuned on FUNSD + SROIE + CORD train "
                   "(original project, models/ocr/; also checkpoints/printed_v1_frozen/ there)",
    "models/doctr/fast_base": "text detector: docTR pretrained fast_base, unchanged (docTR release v0.8.1, "
                              "https://github.com/mindee/doctr/releases/download/v0.8.1/fast_base-688a8b34.pt)",
    "models/doctr/crnn": "docTR pretrained crnn_mobilenet_v3_large, unchanged, for weights='pretrained' (docTR "
                         "release v0.3.1, https://github.com/mindee/doctr/releases/download/v0.3.1/"
                         "crnn_mobilenet_v3_large_pt-f5259ec2.pt)",
    "models/scanner_real_metrics": "held-out metrics of the real-photo fine-tuned page scanner",
    "models/scanner_real.": "page scanner fine-tuned on real photos (original project, models/scanner_real.joblib)",
    "models/scanner.": "page scanner trained on synthetic photos only (original project, models/scanner.joblib; "
                       "fallback when the fine-tuned one cannot be read)",
    "models/scanner_metrics": "held-out metrics of the synthetic page scanner",
    "checkpoints/orientation_v1/": "page orientation: docTR mobilenet_v3_small_page_orientation fine-tuned",
    "checkpoints/scriptclf_v1/": "printed / handwritten routing CNN",
    "checkpoints/handwriting_v1/": "handwriting reader: microsoft/trocr-small-handwritten fine-tuned (fp16)",
}
SKIP_SUFFIXES = (".pyc", ".pyo")


def _skip_dir(name: str) -> bool:
    return name.startswith(".") or name == "__pycache__"


def _skip_file(name: str) -> bool:
    return name == "MANIFEST.json" or name.startswith(".") or name.endswith(SKIP_SUFFIXES)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: str = ROOT) -> dict:
    files = {}
    for d, dirnames, names in os.walk(root):
        dirnames[:] = sorted(dn for dn in dirnames if not _skip_dir(dn))
        for n in sorted(names):
            if _skip_file(n):
                continue
            path = os.path.join(d, n)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            source = next((v for k, v in SOURCES.items() if rel.startswith(k)), "")
            files[rel] = {"bytes": os.path.getsize(path), "sha256": sha256(path), "source": source}
    files = dict(sorted(files.items()))
    return {"about": "Every model file the ocr_scanner package loads; nothing is downloaded at run time. "
                     "Licences and attribution: MODELS_AND_DATA.md.",
            "copied_from": "Kshitij-Prakash10 repo-trial (Health Diary) at merge commit c849d7e, plus the two docTR "
                           "release files named in 'source'",
            "total_bytes": sum(f["bytes"] for f in files.values()), "files": files}


def check_manifest(root: str = ROOT) -> list[str]:
    """Compare MANIFEST.json in `root` against disk without modifying any file. Returns mismatch messages."""
    manifest_path = os.path.join(root, "MANIFEST.json")
    if not os.path.isfile(manifest_path):
        return [f"missing manifest: {manifest_path}"]
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            recorded = json.load(f)
    except (OSError, UnicodeDecodeError, ValueError) as err:
        return [f"unreadable manifest {manifest_path}: {err}"]
    if not isinstance(recorded, dict) or not isinstance(recorded.get("files"), dict):
        return [f"invalid manifest structure: {manifest_path}"]
    expected = build_manifest(root)
    rec_files = recorded["files"]
    exp_files = expected["files"]
    errors: list[str] = []
    for missing in sorted(set(rec_files) - set(exp_files)):
        errors.append(f"missing on disk: {missing}")
    for extra in sorted(set(exp_files) - set(rec_files)):
        errors.append(f"unlisted on disk: {extra}")
    for rel in sorted(set(rec_files) & set(exp_files)):
        if rec_files[rel] != exp_files[rel]:
            errors.append(f"mismatch for {rel}: manifest={rec_files[rel]} disk={exp_files[rel]}")
    if recorded.get("total_bytes") != expected["total_bytes"]:
        errors.append(f"total_bytes mismatch: manifest={recorded.get('total_bytes')} disk={expected['total_bytes']}")
    for key in ("about", "copied_from"):
        if recorded.get(key) != expected[key]:
            errors.append(f"{key} mismatch")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write or verify src/ocr_scanner/weights/MANIFEST.json.")
    parser.add_argument("--check", action="store_true",
                        help="verify MANIFEST.json against weights/ on disk without rewriting")
    parser.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.check:
        errors = check_manifest(args.root)
        if errors:
            for e in errors:
                print(e, file=sys.stderr)
            return 1
        with open(os.path.join(args.root, "MANIFEST.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"OK: {len(data['files'])} files, {data['total_bytes'] / 1e6:.1f} MB")
        return 0
    out = build_manifest(args.root)
    with open(os.path.join(args.root, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"{len(out['files'])} files, {out['total_bytes'] / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
