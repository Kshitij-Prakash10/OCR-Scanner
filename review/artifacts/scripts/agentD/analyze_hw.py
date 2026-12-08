import json, statistics as st, sys, csv
R = "/home/user/testwork/results/"
recs = [json.loads(l) for l in open(R + "agentD_handwriting.jsonl")]
iam = [r for r in recs if r["group"] == "iam"]
print("IAM n", len(iam))
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
print("IAM mean CER (norm) %.4f  raw %.4f  WER %.4f  median CER %.4f" % (mean([r["cer"] for r in iam]), mean([r["cer_raw"] for r in iam]), mean([r["wer"] for r in iam]), st.median([r["cer"] for r in iam])))
tot_ed = sum(r["cer"] * len(r["gt"]) for r in iam)  # approx micro
lines = [l for r in iam for l in r["lines"]]
print("IAM output lines", len(lines), "handwritten", sum(l["script"] == "handwritten" for l in lines), "routed", sum(l["hw_text"] is not None for l in lines))
print("IAM images with all lines handwritten", sum(all(l["script"] == "handwritten" for l in r["lines"]) and r["lines"] != [] for r in iam), "with >1 line", sum(len(r["lines"]) > 1 for r in iam), "empty", sum(not r["lines"] for r in iam))
print("IAM turned", sum(r["preprocessing"]["quarter_turns"] != 0 for r in iam), [(r["file"], r["preprocessing"]["quarter_turns"]) for r in iam if r["preprocessing"]["quarter_turns"]])
print("IAM flipcheck flipped", sum(bool((r["preprocessing"].get("flip_check") or {}).get("flipped")) for r in iam))
print("IAM confirm_numbers any", [(r["file"], [l["text"] for l in r["lines"] if l["confirm"]]) for r in iam if any(l["confirm"] for l in r["lines"])])
ok = [r for r in iam if r["preprocessing"]["quarter_turns"] == 0 and r["lines"]]
print("IAM not turned: n", len(ok), "mean CER %.4f WER %.4f" % (mean([r["cer"] for r in ok]), mean([r["wer"] for r in ok])))
confs_hw = [l["conf"] for l in lines if l["script"] == "handwritten"]
confs_pr = [l["conf"] for l in lines if l["script"] == "printed"]
print("conf hw mean %.3f min %.3f; printed mean %.3f" % (mean(confs_hw), min(confs_hw), mean(confs_pr) if confs_pr else -1))
print("low_conf lines", sum(l["conf"] < 0.5 for l in lines))
# correlation of conf with CER for single-line results
import numpy as np
pairs = [(mean([l["conf"] for l in r["lines"]]), r["cer"]) for r in iam if r["lines"]]
print("corr(conf, CER) = %.3f" % np.corrcoef(*zip(*pairs))[0, 1])
for r in sorted(iam, key=lambda r: -r["cer"])[:10]:
    print("WORST", r["file"], round(r["cer"], 3), r["preprocessing"]["quarter_turns"], "|", r["gt"], "|", r["hyp"], "|", [round(l["conf"], 2) for l in r["lines"]])
ph = [r for r in recs if r["group"] == "photo_hw"]
print("\nPHOTOS")
for r in ph:
    print(r["file"], r["variant"], round(r["cer"], 3), round(r["wer"], 3), r["preprocessing"]["quarter_turns"], r["scanner"]["used"], r["scanner"]["reason"], [(l["script"], round(l["conf"], 2)) for l in r["lines"]], "|", r["hyp"])
sel = [r for r in ph if r["row_idx"] != 12 and not (r["row_idx"] == 0 and r["variant"] == "as_is")]
print("photos (rows 0-11, row0 unmirrored) n", len(sel), "mean CER %.4f WER %.4f" % (mean([r["cer"] for r in sel]), mean([r["wer"] for r in sel])))
pl = [l for r in sel for l in r["lines"]]
print("photo lines", len(pl), "handwritten", sum(l["script"] == "handwritten" for l in pl))
print("\nFORMS")
fo = [r for r in recs if r["group"] == "forms"]
agg = {}
for r in fo:
    for k, f in r["fields"].items():
        a = agg.setdefault(k, {"n": 0, "exact": 0, "hw": 0, "confirm": 0})
        a["n"] += 1; a["exact"] += f["found_exact"]; a["hw"] += f["script"] == "handwritten"; a["confirm"] += bool(f["confirm"])
    print(r["file"], {k: (f["gt"], f["found_exact"], f["script"], f["confirm"]) for k, f in r["fields"].items()}, "| line:", r["fields"]["DATE"]["best_line"])
print(agg)
print("\nDOSES")
do = [r for r in recs if r["group"] == "dose"]
rows = []
for fam in ("printed", "hand"):
    g = [r for r in do if r["font"].startswith(fam)]
    print(fam, "n", len(g), "exact text", sum(r["hyp"] == r["gt"] for r in g), "numbers exact", sum(r["numbers_exact"] for r in g),
          "mean CER %.3f" % mean([r["cer"] for r in g]), "any hw", sum(r["any_handwritten"] for r in g), "routed", sum(r["routed"] for r in g),
          "confirm", sum(r["confirm_any"] for r in g), "has_numbers", sum(r["has_numbers_any"] for r in g))
with open(R + "agentD_doses.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["font", "gt", "hyp", "cer", "numbers_exact", "any_handwritten", "routed", "confirm_any", "has_numbers_any", "line_confs"])
    for r in do:
        w.writerow([r["font"], r["gt"], r["hyp"], round(r["cer"], 4), r["numbers_exact"], r["any_handwritten"], r["routed"], r["confirm_any"], r["has_numbers_any"], [round(l["conf"], 3) for l in r["lines"]]])
# dangerous: dose lost (numbers not exact) and nothing flagged
bad = [r for r in do if not r["numbers_exact"] and not r["confirm_any"]]
print("numbers wrong and no confirm flag:", len(bad), [(r["font"], r["gt"], r["hyp"], [round(l["conf"], 2) for l in r["lines"]]) for r in bad])
bad2 = [r for r in do if not r["numbers_exact"] and not r["confirm_any"] and all(l["conf"] >= 0.5 for l in r["lines"]) and r["lines"]]
print("numbers wrong, no confirm, all lines conf>=0.5:", [(r["font"], r["gt"], r["hyp"]) for r in bad2])
with open(R + "agentD_iam.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "gt", "hyp", "cer_norm", "cer_raw", "wer", "quarter_turns", "orientation_conf", "flip_flipped", "scripts", "confs", "confirm"])
    for r in iam:
        w.writerow([r["file"], r["gt"], r["hyp"], round(r["cer"], 4), round(r["cer_raw"], 4), round(r["wer"], 4), r["preprocessing"]["quarter_turns"],
                    r["preprocessing"]["orientation_confidence"], (r["preprocessing"].get("flip_check") or {}).get("flipped"),
                    [l["script"] for l in r["lines"]], [round(l["conf"], 3) for l in r["lines"]], [l["confirm"] for l in r["lines"]]])
print("violations:", [(r.get("file") or r.get("font"), r["violations"]) for r in recs if r.get("violations")])
print("errors:", [r for r in recs if "error" in r])
