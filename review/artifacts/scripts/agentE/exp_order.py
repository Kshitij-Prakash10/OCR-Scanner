# Reading-order experiments on agent C's raw v2 word boxes (word texts only, so baseline and variants are comparable).
import json, glob, re, numpy as np, statistics as st
from rapidfuzz.distance import Levenshtein as L
from ocr_scanner.common import group_lines
D = '/home/user/testwork/data/'; R = '/home/user/testwork/results/agentC_raw/v2/'
def norm(s): return re.sub(r'\s+', ' ', s).strip().lower()
def cer(gt, hyp): return L.distance(norm(gt), norm(hyp)) / max(1, len(norm(gt)))
def text(words, groups): return "\n".join(" ".join(words[i]['text'] for i in g) for g in groups)
def slope(b):
    cx, cy, h = (b[:, 0]+b[:, 2])/2, (b[:, 1]+b[:, 3])/2, b[:, 3]-b[:, 1]
    sl = []
    for i in range(len(b)):
        best = None
        for j in range(len(b)):
            if j == i or b[j, 0] < b[i, 2] - 0.2*h[i]: continue
            ov = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
            if ov < 0.3*min(h[i], h[j]) or b[j, 0]-b[i, 2] > 6*max(h[i], h[j]): continue
            if best is None or b[j, 0] < b[best, 0]: best = j
        if best is not None and cx[best] != cx[i]: sl.append((cy[best]-cy[i])/(cx[best]-cx[i]))
    return float(np.median(sl)) if sl else 0.0
def deslant(b, s):
    b = b.copy(); cx = (b[:, 0]+b[:, 2])/2; b[:, 1] -= cx*s; b[:, 3] -= cx*s; return b
def two_col(b, W):
    # split each line into segments at large gaps, then read left-column segments before right-column ones
    segs = group_lines(b, split_gap=2.0)
    mid = W/2
    left = [g for g in segs if np.mean((b[g, 0]+b[g, 2])/2) < mid]; right = [g for g in segs if g not in left]
    spans = any(b[g, 0].min() < mid*0.8 and b[g, 2].max() > mid*1.2 for g in segs)
    return segs if spans and len(right) < 0.3*len(segs) else left + right
res = {}
for f in sorted(glob.glob(R+'*.json')):
    id_ = f.split('/')[-1][:-5]; ds = id_.split('_')[0]
    if ds not in ('cord', 'sroie', 'funsd', 'doclaynet'): continue
    gt = json.load(open(f'{D}{ds}/{id_}.gt.json'))
    gtt = "\n".join(l if isinstance(l, str) else l['text'] for l in gt['gt_lines'])
    r = json.load(open(f)); w = r['words']
    if not w: continue
    b = np.array([x['box'] for x in w], float)
    s = slope(b)
    row = {'base': cer(gtt, text(w, group_lines(b))), 'slope_deg': np.degrees(np.arctan(s)),
           'deslant': cer(gtt, text(w, group_lines(deslant(b, s)))),
           'split_gap': cer(gtt, text(w, group_lines(b, split_gap=2.0)))}
    if ds == 'doclaynet': row['two_col'] = cer(gtt, text(w, two_col(b, r['page']['width'])))
    res.setdefault(ds, {})[id_] = row
for ds, rows in res.items():
    keys = list(next(iter(rows.values())).keys())
    print(ds, len(rows), {k: round(st.mean(v[k] for v in rows.values()), 3) for k in keys if k != 'slope_deg'},
          'median |slope| deg %.2f' % st.median(abs(v['slope_deg']) for v in rows.values()))
for id_ in ('cord_test_035', 'cord_test_080', 'cord_test_095', 'cord_test_045', 'doclaynet_test_3202', 'doclaynet_test_4002'):
    ds = id_.split('_')[0]; print(id_, {k: round(v, 3) for k, v in res[ds][id_].items()})
