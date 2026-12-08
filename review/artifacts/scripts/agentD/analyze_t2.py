import json, csv, collections
R = "/home/user/testwork/results/"
recs = [json.loads(l) for l in open(R + "agentD_orient_robust.jsonl")]
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
f = lambda x: "-" if x is None else ("%.3f" % x)
errs = [r for r in recs if "error" in r]
print("errors", len(errs))
for r in errs:
    print(r["page"], r["case"], r["error"][-800:])
clean = {r["page"]: r for r in recs if r.get("case") == "clean"}
print("\n## clean")
for p, r in clean.items():
    print(p, "cer_gt", f(r.get("cer_vs_gt")), "wr", f(r.get("word_recall_gt")), "qt", r["preprocessing"]["quarter_turns"], "lines", r["n_lines"], "scanner", r["scanner"]["used"], r["scanner"]["reason"], "s", round(r["wall"], 1))
cd = {r["page"]: r for r in recs if r.get("case") == "clean_deskew"}
for p, r in cd.items():
    print("clean_deskew", p, "dd", r["preprocessing"]["deskew_degrees"], "cer_vs_clean", f(r["cer_vs_clean"]), "cer_gt", f(r.get("cer_vs_gt")))
print("\n## quarter turns")
rows = []
for r in recs:
    if r.get("group") == "orient":
        qt = r["preprocessing"]["quarter_turns"]
        ok = qt == r["expect"]["quarter_turns"]
        rows.append(ok)
        print(r["page"], r["case"], "expect", r["expect"]["quarter_turns"], "got", qt, "oc", r["preprocessing"]["orientation_confidence"], (r["preprocessing"].get("flip_check") or {}).get("flipped"),
              "cer_vs_clean", f(r["cer_vs_clean"]), "cer_gt", f(r.get("cer_vs_gt")), "PASS" if ok else "FAIL")
print("quarter-turn accuracy", sum(rows), "/", len(rows))
by = collections.defaultdict(list)
for r in recs:
    if r.get("group") == "orient":
        by[r["case"]].append(r)
for c, rs in by.items():
    print(c, "correct", sum(x["preprocessing"]["quarter_turns"] == x["expect"]["quarter_turns"] for x in rs), "/", len(rs), "mean cer_vs_clean", f(mean([x["cer_vs_clean"] for x in rs])))
print("\n## skew")
by = collections.defaultdict(list)
for r in recs:
    if r.get("group") == "skew":
        by[(r["case"], r["deskew"])].append(r)
        print(r["page"], r["case"], "deskew" if r["deskew"] else "plain", "qt", r["preprocessing"]["quarter_turns"], "dd", r["preprocessing"]["deskew_degrees"], "cer_vs_clean", f(r["cer_vs_clean"]), "cer_gt", f(r.get("cer_vs_gt")), "wr", f(r.get("word_recall_gt")))
for (c, d), rs in sorted(by.items()):
    dd = [x["preprocessing"]["deskew_degrees"] for x in rs]
    print("SKEW", c, "deskew" if d else "plain", "n", len(rs), "mean cer_vs_clean", f(mean([x["cer_vs_clean"] for x in rs])), "qt!=0:", sum(x["preprocessing"]["quarter_turns"] != 0 for x in rs),
          "deskew_degrees", dd, "angle err<=1:", sum(abs(x + float(c[4:])) <= 1.0 for x in dd) if d else "")
print("\n## degradations")
by = collections.defaultdict(list)
for r in recs:
    if r.get("group") == "degrade":
        by[r["case"]].append(r)
        print(r["page"], r["case"], "qt", r["preprocessing"]["quarter_turns"], "cer_vs_clean", f(r["cer_vs_clean"]), "cer_gt", f(r.get("cer_vs_gt")), "wr", f(r.get("word_recall_gt")),
              "scanner", r["scanner"]["used"], r["scanner"]["reason"], "page_dims", r.get("page_dims"), "in", r["input_size"], "s", round(r["wall"], 1))
with open(R + "agentD_degradation_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["degradation", "n", "mean_cer_vs_clean", "mean_cer_vs_gt(ordered-gt pages)", "mean_word_recall", "clean_mean_word_recall_same_pages", "quarter_turns!=0", "scanner_used"])
    for c, rs in by.items():
        wr = [x["word_recall_gt"] for x in rs if x.get("word_recall_gt") is not None]
        cwr = [clean[x["page"]].get("word_recall_gt") for x in rs if clean[x["page"]].get("word_recall_gt") is not None]
        row = [c, len(rs), round(mean([x["cer_vs_clean"] for x in rs]), 4), round(mean([x["cer_vs_gt"] for x in rs if x.get("cer_vs_gt") is not None]), 4),
               round(mean(wr), 4), round(mean(cwr), 4), sum(x["preprocessing"]["quarter_turns"] != 0 for x in rs), sum(bool(x["scanner"]["used"]) for x in rs)]
        w.writerow(row)
        print("DEG", row)
print("\nviolations", [(r["page"], r["case"], r["violations"]) for r in recs if r.get("violations")])
