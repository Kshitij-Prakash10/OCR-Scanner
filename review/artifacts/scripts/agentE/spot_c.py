import json, csv, re, statistics as st, sys
from rapidfuzz.distance import Levenshtein as L
R='/home/user/testwork/results/'
rows=[json.loads(l) for l in open(R+'agentC_results.jsonl')]
print('records',len(rows), {v:sum(r['variant']==v for r in rows) for v in set(r['variant'] for r in rows)})
csvrows=list(csv.DictReader(open(R+'agentC_summary.csv')))
v2=[r for r in csvrows if r['variant']=='v2']
for ds in ['funsd','sroie','cord','doclaynet','bundled']:
    xs=[float(r['cer_relaxed']) for r in v2 if r['dataset']==ds]
    ws=[float(r['wer_relaxed']) for r in v2 if r['dataset']==ds]
    print(ds,len(xs),'cer_rel mean %.3f med %.3f'%(st.mean(xs),st.median(xs)),'wer_rel %.3f'%st.mean(ws))
real=[r for r in v2 if r['dataset']!='bundled']
print('all real',len(real),'%.3f %.3f'%(st.mean(float(r['cer_relaxed']) for r in real),st.median(float(r['cer_relaxed']) for r in real)))
# independent recompute of relaxed CER from raw text + GT
def norm(s): return re.sub(r'\s+',' ',s).strip().lower()
import os
for id_ in ['cord_test_035','doclaynet_test_3202','sroie_test_000','funsd_test_19','cord_test_050']:
    ds=id_.split('_')[0]
    gt=json.load(open(f'/home/user/testwork/data/{ds}/{id_}.gt.json'))
    gtl=gt['gt_lines']; gtt="\n".join(gtl if isinstance(gtl[0],str) else [l['text'] if isinstance(l,dict) else str(l) for l in gtl])
    raw=json.load(open(R+f'agentC_raw/v2/{id_}.json'))
    hyp=raw['text']
    c=L.distance(norm(gtt),norm(hyp))/max(1,len(norm(gtt)))
    rep=[r for r in v2 if r['id']==id_][0]['cer_relaxed']
    print(id_,'recomputed %.3f reported %s'%(c,rep), 'scanner', raw['scanner'].get('used'), raw['scanner'].get('read_confidence'))
# scanner double reads
v2j=[r for r in rows if r['variant']=='v2']
from collections import Counter
print(Counter(r['scanner']['reason'] for r in v2j))
two=[r for r in v2j if r['scanner']['reason']=='the crop does not read better than the whole photo' or r['scanner']['used']]
one=[r for r in v2j if r not in two]
print('double-read',len(two),'mean rt %.2f'%st.mean(r['runtime_s'] for r in two),'single',len(one),'%.2f'%st.mean(r['runtime_s'] for r in one))
# confirm/lowconf counts
for ds in ['funsd','sroie','cord','doclaynet']:
    print(ds,'confirm',sum(r['n_confirm_numbers'] for r in v2j if r['dataset']==ds),'low',sum(r['n_low_conf'] for r in v2j if r['dataset']==ds),'hw',sum(r['n_handwritten'] for r in v2j if r['dataset']==ds))
