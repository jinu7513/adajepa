from common27 import *
from collections import defaultdict
gates={};out=[];group=defaultdict(list)
for v in rows(M/'manifest.csv'):
 if v['bank']!='V5x15x32' or not v['checkpoint']:continue
 m,i=v['model'],int(v['seed'])
 p=path(m,i)/'selection.json'
 if not p.exists() and not i:p=O/'eligibility'/m/'selection.json'
 status='unresolved';a={}
 if p.exists():
  a=read(p);assert a['checkpoint_metrics']['5']['sha256']==v['checkpoint']
  status='pass' if 5 in a['eligible_epochs'] else 'failed'
 gates[m,i]=status
 out.append(dict(model=m,seed=i,gate=status,hash=v['checkpoint'],source='supplemental' if O/'eligibility' in p.parents else 'native',selector_epoch=a.get('selected_epoch'),window_hash=a.get('sample_indices_sha256')))
write(M/'eligibility.csv',out)
cond=[]
for r in rows(M/'contrasts.csv'):
 k=r['contrast'];ii={'0':[0],'1':[1],'2':[2],'rep12':[1,2],'all012':[0,1,2]}[r['seed']]
 if k in ['J_C','J_S','J_C-J_S']:ms=[x+str(n) for x in ('CS' if '-' in k else k[-1]) for n in range(4,8)]
 elif k=='C67-S67':ms=['S6','S7','C6','C7']
 elif 'to' in k:ms=[k[:2],k[0]+k[-1]]
 elif k.startswith('V5'):ms=['S7','C7']
 else:ms=[x+'7'+a for x in ('CS' if k.startswith('I') else k[0]) for a in ['', '-'+k.split('_')[1]]]
 unknown=[m+str(i) for m in ms for i in ii if gates.get((m,i))!='pass']
 cond.append(dict(**r,failed_or_pending=' '.join(unknown),eligible_only=r['value'] if not unknown else ''))
write(M/'sensitivity.csv',cond)
