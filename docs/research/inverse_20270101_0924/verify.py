from base import *
def validate():
 reg=read(I/'freeze.json')
 for f,h in reg['pins'].items():assert sha(f)==h,f
 source=read(gate.T/'protocol.json');sample=[];ids=[]
 for split in ['train','val']:
  for f in sorted(replay.glob(split+'_*.npz')):
   h=sha(f);assert h==source['replay_hash'][f.name]
   t=np.load(f);e=int(t['episode']);ids.append(e)
   a=t['actions'];assert a.shape==(100,2)
   sample.append(dict(split=split,episode=e,sha=h,actions=hashlib.sha256(a.tobytes()).hexdigest(),fold='',windows=18,contacts=int(t['contact'].reshape(20,5)[2:].any(1).sum())))
 assert len(set(ids))==len(ids)==63 and sum(r['contacts'] for r in sample if r['split']=='val')==170
 for r in sample:
  if r['split']=='train':r['fold']=sorted(ids[:48]).index(r['episode'])%5
 write(I/'split.csv',sample)
 assert set(ids[48:])=={int(t['episode']) for t in rows(I/'starts.csv')}
 inv=rows(I/'inventory.csv')
 assert len(inv)==36 and sum(x['gate']=='pass' for x in inv)==32
 tabs=rows(I/'probes.csv');cases=set((r['model'],int(r['seed'])) for r in tabs)
 assert len(cases)>=32 and len(tabs)==88*len(cases)
 assert len(rows(I/'discovery.csv'))==16
 assert len(rows(I/'parity.csv'))==98 and len(rows(I/'sensitivity.csv'))==112
 import gzip
 with gzip.open(I/'episode_totals.csv.gz','rt') as z:assert len(list(csv.DictReader(z)))==1320*len(cases)
 assert len([r for r in rows(I/'bank_sources.csv') if r.get('anchor_max') and float(r['anchor_max'])<=.002])>=30
 assert len(rows(I/'features.csv'))==3*len(cases)
 assert all(int(r['n'])=={'all':270,'contact':170,'free':100}[r['subset']] for r in tabs)
 tasks=rows(I/'tasks.csv');dep=rows(I/'deployment.csv');miss=rows(I/'pending_deployment.csv')
 assert len(tasks)==len(dep)*50 and len({(r['model'],r['seed'],r['color'],r['task']) for r in tasks})==len(tasks)
 assert len(dep)+len(miss)==72 and len([t for t in dep if t['model'][0]=='C'])==24
 for r in dep:
  a=[q for q in tasks if q['model']==r['model'] and q['seed']==r['seed'] and q['color']==('Default' if r['color']=='default' else 'Red')]
  assert len(a)==50 and sum(int(q['success']) for q in a)==int(r['success'])
  assert [q['task_key'] for q in a]==[ident([phys,t]) for t in ev.tasks]
 resp=rows(I/'response.csv');assert len([r for r in resp if r['color'].isdigit() and r['model'][0]=='C'])==192
 for r in resp:assert int(r['candidates'])==480 and np.isclose(float(r['NSE']),float(r['loss'])/float(r['signal']))
 for k in ['metrics','contrasts']:
  assert min(int(a['valid']) for a in rows(I/(k+'.csv')))>=9500
 raw=rows(I/'contrasts.csv')
 for key,v in zip(['delta0','delta1','J'],[-4,26,30]):
  row=next(q for q in raw if (q['regime'],q['seed'],q['color'],q['contrast'],q['metric'])==('C','0','Red',key,'success_pp'))
  assert np.isclose(float(row['value']),v)
 prm=next(q for q in raw if (q['regime'],q['seed'],q['color'],q['contrast'],q['metric'])==('C','rep','Red','delta1','actions_delta_observed_all_R2'))
 assert len(prm)>0
 save(I/'validation.json',dict(handoff='68e55f0',freeze=sha(I/'freeze.json'),queue_unchanged=sha(queue)==reg['queue'],passed=True,renderer_hash_match=source['source_hash']==sha(L/'scripts/robustness_suite/analyse.py'),replay_hashes=len(sample),train=48,val=15,overlap=0,bank_same_heldout_ids=True,probed=len(cases),existing_deployments=len(dep),tasks=len(tasks),pending=len(miss),checkpoints_h1=len({(x['model'],x['seed']) for x in resp}),panel16=len([x for x in resp if x['color'].isdigit()])//16,seed0_max_action_R2_difference=max(abs(float(t['difference'])) for t in rows(I/'discovery.csv')),legacy_first_episode_max_abs=max(float(t['max_error']) for t in rows(I/'features.csv') if t['max_error']),bootstrap=10000,seed=1215))
if __name__=='__main__':validate()
