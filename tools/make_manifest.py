"""Write src/ocr_scanner/weights/MANIFEST.json: size and SHA-256 of every bundled model file.

    python tools/make_manifest.py          # after adding or replacing a file in weights/
"""
from __future__ import annotations

import hashlib
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "ocr_scanner", "weights")
SOURCES = {
    "models/ocr/": "printed recogniser: docTR crnn_mobilenet_v3_large fine-tuned on FUNSD + SROIE + CORD train "
                   "(original project, models/ocr/; also checkpoints/printed_v1_frozen/ there)",
    "models/doctr/fast_base": "text detector: docTR pretrained fast_base, unchanged (docTR release v0.8.1, "
                              "https://github.com/mindee/doctr/releases/download/v0.8.1/fast_base-688a8b34.pt)",
    "models/doctr/crnn": "docTR pretrained crnn_mobilenet_v3_large, unchanged, for weights='pretrained' (docTR "
                         "release v0.3.1, https://github.com/mindee/doctr/releases/download/v0.3.1/"
                         "crnn_mobilenet_v3_large_pt-f5259ec2.pt)",
    "models/scanner_real": "page scanner fine-tuned on real photos (original project, models/scanner_real.joblib)",
    "models/scanner.": "page scanner trained on synthetic photos only (original project, models/scanner.joblib; "
                       "fallback when the fine-tuned one cannot be read)",
    "models/scanner_metrics": "held-out metrics of the synthetic page scanner",
    "checkpoints/orientation_v1/": "page orientation: docTR mobilenet_v3_small_page_orientation fine-tuned",
    "checkpoints/scriptclf_v1/": "printed / handwritten routing CNN",
    "checkpoints/handwriting_v1/": "handwriting reader: microsoft/trocr-small-handwritten fine-tuned (fp16)",
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files = {}
    for d, _, names in os.walk(ROOT):
        for n in sorted(names):
            path = os.path.join(d, n)
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            if rel == "MANIFEST.json":
                continue
            source = next((v for k, v in SOURCES.items() if rel.startswith(k)), "")
            files[rel] = {"bytes": os.path.getsize(path), "sha256": sha256(path), "source": source}
    files = dict(sorted(files.items()))
    out = {"about": "Every model file the ocr_scanner package loads; nothing is downloaded at run time. "
                    "Licences and attribution: MODELS_AND_DATA.md.",
           "copied_from": "Kshitij-Prakash10 repo-trial (Health Diary) at merge commit c849d7e, plus the two docTR "
                          "release files named in 'source'",
           "total_bytes": sum(f["bytes"] for f in files.values()), "files": files}
    with open(os.path.join(ROOT, "MANIFEST.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"{len(files)} files, {out['total_bytes'] / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
