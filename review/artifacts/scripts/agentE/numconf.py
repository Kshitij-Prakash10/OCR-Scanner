import json,glob,re
from collections import Counter
D='/home/user/testwork/data/'; R='/home/user/testwork/results/agentC_raw/v2/'
toks=[]  # (conf, correct, line_conf, dataset)
for f in glob.glob(R+'*.json'):
    id_=f.split('/')[-1][:-5]; ds=id_.split('_')[0]
    if ds not in ('funsd','sroie','cord'): continue
    gt=json.load(open(f'{D}{ds}/{id_}.gt.json'))
    gtl=gt['gt_lines']; text=" ".join(gtl if isinstance(gtl[0],str) else [l['text'] for l in gtl])
    gtset=Counter(t.strip(".,:;()").lower() for t in text.split())
    r=json.load(open(f))
    for w in r['words']:
        t=w['text'].strip(".,:;()")
        if not any(c.isdigit() for c in t) or w.get('line') is None: continue
        ln=r['lines'][w['line']]
        if ln['script']!='printed': continue
        toks.append((w['confidence'], gtset[t.lower()]>0, ln['confidence'], ln['low_confidence'], ln['confirm_numbers']))
n=len(toks); wrong=[t for t in toks if not t[1]]
print('numeric tokens on printed lines',n,'not in GT',len(wrong))
print(' of wrong: line low_conf',sum(t[3] for t in wrong),'confirm',sum(t[4] for t in wrong))
for th in (0.6,0.7,0.8,0.9,0.95):
    fl=[t for t in toks if t[0]<th]
    tp=sum(not t[1] for t in fl)
    print(f'word conf<{th}: flagged {len(fl)} ({len(fl)/n:.0%}), catches {tp}/{len(wrong)} wrong ({tp/len(wrong):.0%}), precision {tp/max(1,len(fl)):.0%}')
