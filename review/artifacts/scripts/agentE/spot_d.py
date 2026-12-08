import json, csv, statistics as st, ast
from collections import Counter
R='/home/user/testwork/results/'
iam=list(csv.DictReader(open(R+'agentD_iam.csv')))
print('IAM n',len(iam),'cer_norm mean %.4f median %.4f raw %.4f wer %.4f'%(st.mean(float(r['cer_norm']) for r in iam),st.median(float(r['cer_norm']) for r in iam),st.mean(float(r['cer_raw']) for r in iam),st.mean(float(r['wer']) for r in iam)))
print('qt',Counter(r['quarter_turns'] for r in iam),'flipped',sum(r['flip_flipped']=='True' for r in iam))
nt=[r for r in iam if r['quarter_turns']=='0']
print('not turned',len(nt),'cer %.4f'%st.mean(float(r['cer_norm']) for r in nt))
conf=[c for r in iam for c in ast.literal_eval(r['confirm'])]
print('IAM lines',len(conf),'confirm',sum(conf), 'gt with digit', sum(any(ch.isdigit() for ch in r['gt']) for r in iam))
# orientation confs of turned
for r in iam:
    if r['quarter_turns']!='0': print('  turned',r['file'],r['quarter_turns'],r['orientation_conf'],r['flip_flipped'],repr(r['hyp'][:40]))
var=[json.loads(l) for l in open(R+'agentD_iam_variants.jsonl')]
print(Counter(v['variant'] for v in var))
for name in set(v['variant'] for v in var):
    xs=[v for v in var if v['variant']==name and 'cer' in v]
    if xs: print(name,len(xs),'cer %.4f'%st.mean(v['cer'] for v in xs), 'turned', sum((v.get('preprocessing') or {}).get('quarter_turns',0)!=0 for v in xs))
doses=list(csv.DictReader(open(R+'agentD_doses.csv')))
print('doses',len(doses))
for grp in ['printed','hand']:
    g=[d for d in doses if d['font'].startswith(grp)]
    print(grp,len(g),'exact',sum(float(d['cer'])==0 for d in g),'numbers exact',sum(d['numbers_exact']=='True' for d in g),'routed',sum(d['routed']=='True' for d in g),'hw',sum(d['any_handwritten']=='True' for d in g),'confirm',sum(d['confirm_any']=='True' for d in g))
bad=[d for d in doses if d['numbers_exact']=='False' and d['confirm_any']=='False']
print('wrong numbers, no confirm',len(bad))
allhi=[d for d in bad if all(c>=0.5 for c in ast.literal_eval(d['line_confs']))]
print(' all lines conf>=0.5',len(allhi))
for d in bad: print('  ',d['font'],repr(d['gt']),'->',repr(d['hyp']),d['line_confs'])
do=list(csv.DictReader(open(R+'agentD_doses_orientation.csv')))
print('orient probe turned',sum(d['turned']=='True' for d in do),'of',len(do), Counter(d['predict_k'] for d in do if d['turned']=='True'))
print('exact on',sum(d['exact_on']=='True' for d in do),'off',sum(d['exact_off']=='True' for d in do),'numbers on',sum(d['numbers_exact_on']=='True' for d in do),'off',sum(d['numbers_exact_off']=='True' for d in do))
