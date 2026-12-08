"""Download test data for agent D via the datasets-server rows API. Run with python -I."""
import json, os, sys, time, urllib.request, urllib.parse

BASE = "/home/user/testwork/data"


def get(url, tries=4):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:
            print("retry", url[:100], e, file=sys.stderr)
            time.sleep(3 + 5 * t)
    raise RuntimeError(url)


def rows(ds, split, offset, length, config="default"):
    q = urllib.parse.urlencode(dict(dataset=ds, config=config, split=split, offset=offset, length=length))
    return json.loads(get("https://datasets-server.huggingface.co/rows?" + q))["rows"]


def save(name, ds, split, idxs, textkey, imgkey="image", extra=()):
    out = os.path.join(BASE, name)
    os.makedirs(out, exist_ok=True)
    meta = []
    for i in idxs:
        r = rows(ds, split, i, 1)[0]
        row = r["row"]
        src = row[imgkey]["src"]
        ext = ".png" if ".png" in src.split("?")[0] else ".jpg"
        fn = f"{split}_{r['row_idx']:05d}{ext}"
        with open(os.path.join(out, fn), "wb") as f:
            f.write(get(src))
        m = {"file": fn, "dataset": ds, "split": split, "row_idx": r["row_idx"], "gt": row.get(textkey)}
        for k in extra:
            m[k] = row.get(k)
        meta.append(m)
        print(name, fn, str(m["gt"])[:60])
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


which = sys.argv[1:]
if "iam" in which:
    save("iam_line", "Teklia/IAM-line", "test", [i * 97 for i in range(30)], "text")
if "rawwerks" in which:
    save("rawwerks_hw", "rawwerks/handwriting-ocr-all", "train", range(13), "text")
if "forms" in which:
    save("ift_hw_forms", "ift/handwriting_forms", "test", [i * 50 for i in range(10)], "ground_truth")
if "funsd" in which:
    save("funsd", "nielsr/funsd", "test", [0, 5, 10, 15, 20, 25], "words")
if "sroie" in which:
    save("sroie", "jsdnrs/ICDAR2019-SROIE", "test", [0, 60, 120], "words", extra=("entities",))
