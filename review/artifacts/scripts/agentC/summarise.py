"""Agent C: aggregate agentC_results.jsonl -> CSV + markdown snippets (printed to stdout)."""
import collections
import csv
import json
import statistics as st
import sys

IN = "/home/user/testwork/results/agentC_results.jsonl"
CSV = "/home/user/testwork/results/agentC_summary.csv"

recs = [json.loads(l) for l in open(IN)]
# keep the last record per (variant, id)
d = {}
for r in recs:
    d[(r["variant"], r["id"])] = r
recs = list(d.values())

cols = ["variant", "dataset", "id", "input_size", "runtime_s", "n_lines", "n_words", "mean_line_conf",
        "mean_word_conf", "n_low_conf", "n_handwritten", "n_confirm_numbers", "cer_raw", "cer", "cer_relaxed",
        "cer_orderfree", "wer", "wer_relaxed", "bow_recall", "bow_precision", "bow_recall_relaxed",
        "bow_precision_relaxed", "bow_recall_nopunct", "bow_precision_nopunct", "ref_words", "hyp_words",
        "ref_lines", "quarter_turns", "flipped", "scanner_used", "scanner_reason", "page_w", "page_h",
        "n_violations", "notes_count", "error", "maxrss_mb"]
with open(CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in sorted(recs, key=lambda r: (r["variant"], r["dataset"], r["id"])):
        pre = r.get("preprocessing") or {}
        sc = r.get("scanner") or {}
        pg = r.get("page") or {}
        row = dict(r, quarter_turns=pre.get("quarter_turns"),
                   flipped=(pre.get("flip_check") or {}).get("flipped"), scanner_used=sc.get("used"),
                   scanner_reason=sc.get("reason"), page_w=pg.get("width"), page_h=pg.get("height"),
                   n_violations=len(r.get("violations", [])))
        w.writerow([row.get(c) if not isinstance(row.get(c), float) else round(row.get(c), 4) for c in cols])


def agg(rs, key):
    v = [r[key] for r in rs if r.get(key) is not None]
    if not v:
        return "-"
    return f"{st.mean(v):.3f} / {st.median(v):.3f}"


def table(rs_by, title):
    print(f"\n### {title}\n")
    print("| group | n | CER (ws) mean/median | CER relaxed | CER order-free | WER | WER relaxed | BoW recall relaxed | "
          "BoW precision relaxed | BoW recall (no punct) | runtime s | mean line conf |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, rs in rs_by:
        ok = [r for r in rs if "error" not in r]
        print(f"| {k} | {len(ok)}{'' if len(ok) == len(rs) else f' (+{len(rs)-len(ok)} err)'} | {agg(ok,'cer')} | "
              f"{agg(ok,'cer_relaxed')} | {agg(ok,'cer_orderfree')} | {agg(ok,'wer')} | {agg(ok,'wer_relaxed')} | "
              f"{agg(ok,'bow_recall_relaxed')} | {agg(ok,'bow_precision_relaxed')} | {agg(ok,'bow_recall_nopunct')} | "
              f"{agg(ok,'runtime_s')} | {agg(ok,'mean_line_conf')} |")


DS = ["funsd", "sroie", "cord", "doclaynet", "bundled"]
by = collections.defaultdict(list)
for r in recs:
    by[(r["variant"], r["dataset"])].append(r)
table([(f"v2 / {ds}", by[("v2", ds)]) for ds in DS] +
      [("v2 / all real (4 datasets)", [r for r in recs if r["variant"] == "v2" and r["dataset"] != "bundled"])],
      "v2 default, per dataset")

# subset comparison: only ids that ran in all three variants
ids = {r["id"] for r in recs if r["variant"] == "v1"} & {r["id"] for r in recs if r["variant"] == "v2_noscanner"}
if ids:
    rows = []
    for v in ("v2", "v2_noscanner", "v1"):
        rows.append((f"{v} (subset)", [r for r in recs if r["variant"] == v and r["id"] in ids]))
    for v in ("v2", "v2_noscanner", "v1"):
        for ds in DS:
            rr = [r for r in recs if r["variant"] == v and r["id"] in ids and r["dataset"] == ds]
            if rr:
                rows.append((f"{v} / {ds}", rr))
    table(rows, f"variant comparison on the common subset ({len(ids)} images)")
    # paired differences
    print("\nPaired per-image relaxed CER differences on the subset:")
    base = {r["id"]: r for r in recs if r["variant"] == "v2" and r["id"] in ids}
    for v in ("v2_noscanner", "v1"):
        diffs = []
        for r in recs:
            if r["variant"] == v and r["id"] in ids and "error" not in r and "error" not in base[r["id"]]:
                diffs.append((r["cer_relaxed"] - base[r["id"]]["cer_relaxed"], r["id"]))
        diffs.sort()
        better = sum(1 for x, _ in diffs if x < -1e-9); worse = sum(1 for x, _ in diffs if x > 1e-9)
        print(f"- {v} - v2: mean {st.mean(x for x, _ in diffs):+.4f}; {v} better on {better}, worse on {worse}, "
              f"equal on {len(diffs)-better-worse}; biggest gains {diffs[:3]}; biggest losses {diffs[-3:]}")

print("\n### Worst 10 (v2, relaxed CER)\n")
v2 = sorted([r for r in recs if r["variant"] == "v2" and "error" not in r], key=lambda r: -r["cer_relaxed"])
for r in v2[:10]:
    print(f"- {r['id']}: CER relaxed {r['cer_relaxed']:.3f}, order-free {r['cer_orderfree']:.3f}, WER relaxed "
          f"{r['wer_relaxed']:.3f}, BoW R/P {r['bow_recall_relaxed']:.3f}/{r['bow_precision_relaxed']:.3f}, "
          f"lines {r['n_lines']} (GT {r['ref_lines']}), words {r['hyp_words']} (GT {r['ref_words']}), "
          f"turns {(r.get('preprocessing') or {}).get('quarter_turns')}, scanner used {r['scanner'].get('used')}")

print("\n### Violations\n")
for r in sorted(recs, key=lambda r: (r["variant"], r["id"])):
    if r.get("violations"):
        print(f"- {r['variant']} {r['id']}: {len(r['violations'])}: {r['violations'][:5]}")
print("\n### Errors\n")
for r in recs:
    if "error" in r:
        print(f"- {r['variant']} {r['id']}: {r['error']}\n{r['traceback']}")
print("\n### Notes counts\n")
nc = collections.Counter()
for r in recs:
    for n in r.get("notes_sample", []):
        nc[(r["variant"], n.split(" ")[0] + " " + " ".join(n.split(" ")[2:5]))] += 0
    if r.get("notes_count"):
        nc[(r["variant"], "images with notes")] += 1
print(dict(nc))
print("\n### Preprocessing / scanner\n")
for v in ("v2", "v2_noscanner", "v1"):
    rs = [r for r in recs if r["variant"] == v and "error" not in r]
    if not rs:
        continue
    qt = collections.Counter((r.get("preprocessing") or {}).get("quarter_turns") for r in rs)
    fl = sum(1 for r in rs if ((r.get("preprocessing") or {}).get("flip_check") or {}).get("flipped"))
    su = collections.Counter((r["scanner"].get("used"), r["scanner"].get("reason")) for r in rs)
    hw = sum(r.get("n_handwritten") or 0 for r in rs)
    lines = sum(r.get("n_lines") or 0 for r in rs)
    imgs_hw = [r["id"] for r in rs if r.get("n_handwritten")]
    print(f"- {v}: quarter_turns {dict(qt)}; flipped {fl}; scanner {dict(su)}; handwritten lines {hw}/{lines} "
          f"in {len(imgs_hw)} images; low-conf lines {sum(r.get('n_low_conf') or 0 for r in rs)}; "
          f"confirm_numbers lines {sum(r.get('n_confirm_numbers') or 0 for r in rs)}; max RSS MB "
          f"{max(r.get('maxrss_mb') or 0 for r in rs)}")
    nonzero = [(r['id'], (r.get('preprocessing') or {}).get('quarter_turns')) for r in rs
               if (r.get('preprocessing') or {}).get('quarter_turns')]
    print(f"  turned images: {nonzero}")
    print(f"  images with handwritten lines: {imgs_hw}")
