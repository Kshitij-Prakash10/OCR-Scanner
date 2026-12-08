"""Agent C: failure-pattern analysis on the v2 results (real datasets)."""
import collections
import glob
import json
import os

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

RES = "/home/user/testwork/results"
recs = {}
for l in open(f"{RES}/agentC_results.jsonl"):
    r = json.loads(l)
    recs[(r["variant"], r["id"])] = r


def gtl(i, ds):
    return json.load(open(f"/home/user/testwork/data/{ds}/{i}.gt.json"))


merge = collections.Counter(); split_ = collections.Counter(); words_ref = collections.Counter()
subs = collections.Counter(); dl = collections.Counter(); unmatched = collections.Counter()
hw = collections.Counter(); hw_examples = []
dropped_lines = collections.Counter(); gt_lines_total = collections.Counter()
empty_words = collections.Counter(); empty_words_in_lines = collections.Counter()
for (v, i), r in sorted(recs.items()):
    if v != "v2" or "error" in r:
        continue
    ds = r["dataset"]
    g = gtl(i, ds)
    ref = [w.lower() for w in " ".join(g["gt_lines"]).split()]
    hyp = [w.lower() for w in r["text"].split()]
    words_ref[ds] += len(ref)
    refset = collections.Counter(ref)
    hypset = collections.Counter(hyp)
    # merged words: a hypothesis token equal to 2-3 consecutive GT tokens joined without space
    joins = collections.Counter()
    for k in (2, 3):
        for a in range(len(ref) - k + 1):
            joins["".join(ref[a:a + k])] += 1
    for t in hyp:
        if t not in refset and joins.get(t):
            merge[ds] += 1
    # split words: a GT token equal to 2 consecutive hyp tokens joined
    hjoins = collections.Counter("".join(hyp[a:a + 2]) for a in range(len(hyp) - 1))
    for t in ref:
        if t not in hypset and hjoins.get(t):
            split_[ds] += 1
    # character substitutions between unmatched hyp tokens and their closest unmatched GT tokens
    rem_r = list((refset - hypset).elements())
    rem_h = list((hypset - refset).elements())
    for t in rem_h:
        best, bs = None, 0
        for u in rem_r:
            if len(u) == len(t):
                s = fuzz.ratio(t, u)
                if s > bs:
                    best, bs = u, s
        if best and bs >= 60:
            for op in Levenshtein.editops(best, t):
                if op.tag == "replace":
                    a, b = best[op.src_pos], t[op.dest_pos]
                    subs[(a, b)] += 1
                    if a.isdigit() != b.isdigit() and (a.isalnum() and b.isalnum()):
                        dl[ds] += 1
    # dropped GT lines: GT lines (>=2 chars) with no reasonably matching span in the output
    out = r["text"].lower()
    for gl in g["gt_lines"]:
        s = gl.lower().strip()
        if len(s) < 3:
            continue
        gt_lines_total[ds] += 1
        if fuzz.partial_ratio(s, out) < 60:
            dropped_lines[ds] += 1
    raw = json.load(open(f"{RES}/agentC_raw/v2/{i}.json"))
    for w in raw["words"]:
        if not w["text"].strip():
            empty_words[ds] += 1
            if w["line"] is not None:
                empty_words_in_lines[ds] += 1
    # handwriting route on printed documents
    gt_text = "\n".join(g["gt_lines"]).lower()
    for ln in raw["lines"]:
        if "handwriting_text" not in ln:
            continue
        pt = ln.get("printed_text", ln["text"]) if ln["script"] == "handwritten" else ln["text"]
        ht = ln["handwriting_text"]
        sp = fuzz.partial_ratio(pt.lower(), gt_text) if pt.strip() else 0
        sh = fuzz.partial_ratio(ht.lower(), gt_text) if ht.strip() else 0
        chosen = "handwritten" if ln["script"] == "handwritten" else "printed"
        hw[(ds, "routed")] += 1
        hw[(ds, f"chosen_{chosen}")] += 1
        if chosen == "handwritten":
            hw[(ds, "hw_chosen_better" if sh > sp + 2 else ("hw_chosen_worse" if sh < sp - 2 else "hw_chosen_same"))] += 1
            hw_examples.append((ds, i, pt, ht, round(sp), round(sh), ln["confidence"], ln["confirm_numbers"]))

print("reference words per dataset", dict(words_ref))
print("merged-token count (hyp token = 2-3 GT tokens joined)", dict(merge))
print("split-token count (GT token = 2 hyp tokens joined)", dict(split_))
print("digit<->letter substitutions in near-miss words", dict(dl))
print("top 30 char substitutions (gt->out, lowercased)", subs.most_common(30))
print("GT lines with no fuzzy match >=60 in output (dropped lines)", dict(dropped_lines), "of", dict(gt_lines_total))
print("empty-text words", dict(empty_words), "of which inside a line", dict(empty_words_in_lines))
print("handwriting routing", dict(sorted(hw.items())))
print("lines where the handwriting reading was chosen (ds, id, printed, handwriting, sim_printed, sim_hw, conf, confirm_numbers):")
for e in hw_examples:
    print("  ", e)
