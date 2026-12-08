"""Agent C: download printed-text test images + ground truth from public HF datasets.

Writes /home/user/testwork/data/<dataset>/<id>.<ext> and <id>.gt.json with
{dataset, id, source, split, row_idx, gt_lines: [str], gt_words: [str], notes}.
Run with python -I.
"""
import base64
import collections
import json
import os
import sys
import time
import urllib.parse
import urllib.request

ROOT = "/home/user/testwork/data"
API = "https://datasets-server.huggingface.co/rows?"


def get_json(params, tries=4):
    url = API + urllib.parse.urlencode(params)
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                d = json.load(r)
            if "rows" in d:
                return d
            print("retry", d.get("error", "")[:200], file=sys.stderr)
        except Exception as e:  # noqa
            print("retry", e, file=sys.stderr)
        time.sleep(5 * (t + 1))
    raise RuntimeError("failed " + url)


def fetch(url, path):
    with urllib.request.urlopen(url, timeout=180) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def group_lines(items):
    """items: list of (text, x0, y0, x1, y1). Group into visual lines by vertical overlap; sort by x."""
    items = [i for i in items if i[0].strip()]
    items.sort(key=lambda i: ((i[2] + i[4]) / 2, i[1]))
    lines = []  # each: [ymin, ymax, [items]]
    for it in items:
        yc = (it[2] + it[4]) / 2
        h = max(1, it[4] - it[2])
        best = None
        for ln in lines:
            lh = max(1, ln[1] - ln[0])
            ov = min(ln[1], it[4]) - max(ln[0], it[2])
            if ov > 0.5 * min(h, lh) and ln[0] <= yc <= ln[1] + 0.25 * lh:
                best = ln
        if best is None:
            lines.append([it[2], it[4], [it]])
        else:
            best[0] = min(best[0], it[2]); best[1] = max(best[1], it[4]); best[2].append(it)
    lines.sort(key=lambda ln: (ln[0] + ln[1]) / 2)
    return [" ".join(i[0] for i in sorted(ln[2], key=lambda i: i[1])) for ln in lines]


def save(ds, ident, img_url_or_bytes, ext, meta):
    d = os.path.join(ROOT, ds)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{ident}.{ext}")
    if not os.path.exists(p):
        if isinstance(img_url_or_bytes, bytes):
            open(p, "wb").write(img_url_or_bytes)
        else:
            fetch(img_url_or_bytes, p)
    meta["image"] = p
    meta["id"] = ident
    meta["dataset"] = ds
    meta["gt_words"] = " ".join(meta["gt_lines"]).split()
    json.dump(meta, open(os.path.join(d, f"{ident}.gt.json"), "w"), indent=1)
    print(ds, ident, len(meta["gt_lines"]), "lines", len(meta["gt_words"]), "words", flush=True)


def funsd(n=20):
    d = get_json(dict(dataset="nielsr/funsd", config="default", split="test", offset=0, length=50))
    rows = d["rows"]
    for r in rows[:n]:
        row = r["row"]
        items = [(w, *b) for w, b in zip(row["words"], row["bboxes"])]
        save("funsd", f"funsd_test_{r['row_idx']:02d}", row["image"]["src"], "jpg",
             dict(source="hf:nielsr/funsd (default/test)", split="test", row_idx=r["row_idx"],
                  gt_lines=group_lines(items), notes="lines rebuilt from word boxes"))


def sroie(n=20):
    total = 347
    idxs = [int(i * total / n) for i in range(n)]
    for i in idxs:
        d = get_json(dict(dataset="rth/sroie-2019-v2", config="default", split="test", offset=i, length=1))
        r = d["rows"][0]
        o = r["row"]["objects"]
        items = []
        for t, bb in zip(o["text"], o["bbox"]):
            xs, ys = bb
            items.append((t, min(xs), min(ys), max(xs), max(ys)))
        save("sroie", f"sroie_test_{r['row_idx']:03d}", r["row"]["image"]["src"], "jpg",
             dict(source="hf:rth/sroie-2019-v2 (default/test)", split="test", row_idx=r["row_idx"],
                  gt_lines=group_lines(items), notes="annotated text boxes (ICDAR SROIE task 1/2 GT) regrouped into lines"))


def cord(n=20):
    total = 100
    for k in range(n):
        i = int(k * total / n)
        d = get_json(dict(dataset="naver-clova-ix/cord-v2", config="default", split="test", offset=i, length=1))
        r = d["rows"][0]
        gt = json.loads(r["row"]["ground_truth"])
        items = []
        for vl in gt.get("valid_line", []):
            for w in vl["words"]:
                q = w["quad"]
                xs = [q["x1"], q["x2"], q["x3"], q["x4"]]; ys = [q["y1"], q["y2"], q["y3"], q["y4"]]
                items.append((w["text"], min(xs), min(ys), max(xs), max(ys)))
        rows = collections.defaultdict(list)
        for vl in gt.get("valid_line", []):
            for w in vl["words"]:
                q = w["quad"]
                xs = [q["x1"], q["x2"], q["x3"], q["x4"]]; ys = [q["y1"], q["y2"], q["y3"], q["y4"]]
                rows[w.get("row_id")].append((w["text"], min(xs), min(ys), max(xs), max(ys)))
        ordered = sorted(rows.values(), key=lambda ws: sum((i[2] + i[4]) / 2 for i in ws) / len(ws))
        lines = [" ".join(i[0] for i in sorted(ws, key=lambda i: i[1])) for ws in ordered]
        save("cord", f"cord_test_{r['row_idx']:03d}", r["row"]["image"]["src"], "jpg",
             dict(source="hf:naver-clova-ix/cord-v2 (default/test)", split="test", row_idx=r["row_idx"],
                  gt_lines=lines, gt_lines_geometric=group_lines(items),
                  notes="valid_line words grouped by CORD row_id, rows by mean y, words by x; "
                        "text outside valid_line is not annotated"))


QUALITY = 0.0
SKIP_CATS = ()
OFFSETS = (0, 800, 1600, 2400, 3200, 4000)


def doclaynet(per_cat=2):
    cats = collections.Counter()
    want = {"financial_reports", "scientific_articles", "laws_and_regulations", "government_tenders",
            "manuals", "patents"}
    for off in OFFSETS:
        d = get_json(dict(dataset="docling-project/DocLayNet-v1.1", config="default", split="test",
                          offset=off, length=40))
        for r in d["rows"]:
            row = r["row"]
            md = row["metadata"]
            c = md["doc_category"]
            if c not in want or cats[c] >= per_cat or c in SKIP_CATS:
                continue
            # skip pages with pictures/tables/formulas (category ids: 7 Picture, 9 Table, 4 Formula)
            cids = row["category_id"]
            if any(x in (4, 7, 9) for x in cids):
                continue
            items = []
            for cells in row["pdf_cells"]:
                for c2 in cells:
                    x, y, w, h = c2["bbox"]
                    items.append((c2["text"], x, y, x + w, y + h))
            nw = sum(len(i[0].split()) for i in items)
            if nw < 80:
                continue
            toks = " ".join(i[0] for i in items).split()
            good = sum(1 for t in toks if t.strip(".,;:()\"'").isascii() and t.strip(".,;:()\"'").isalpha())
            if good / max(1, len(toks)) < QUALITY:
                continue
            # keep the PDF text order per layout box (reading order), lines = cells
            lines = [i[0].strip() for i in items if i[0].strip()]
            cats[c] += 1
            save("doclaynet", f"doclaynet_test_{r['row_idx']:04d}", row["image"]["src"], "jpg",
                 dict(source="hf:docling-project/DocLayNet-v1.1 (default/test)", split="test",
                      row_idx=r["row_idx"], doc_category=c, original_filename=md.get("original_filename"),
                      page_no=md.get("page_no"), gt_lines=lines,
                      notes="pdf_cells text (digital-born PDF text layer), page rendered at 1025x1025"))
        if all(cats[c] >= per_cat for c in want):
            break



def doclaynet_more():
    """Second pass: stricter text-quality filter (English, mostly alphabetic ASCII words), new offsets."""
    global QUALITY, OFFSETS, SKIP_CATS
    QUALITY, OFFSETS, SKIP_CATS = 0.7, (400, 1200, 2000, 2800, 3600, 4400), ("patents",)
    doclaynet(per_cat=1)

if __name__ == "__main__":
    which = sys.argv[1:] or ["funsd", "sroie", "cord", "doclaynet"]
    for w in which:
        globals()[w]()
