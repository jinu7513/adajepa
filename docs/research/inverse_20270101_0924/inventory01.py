from base import *
import importlib.metadata as md
def status(m,i,k):
 name=f'{m}_{i}_{k}';d=O/'jobs'/name
 if (d/'done.json').exists():return 'done'
 if (d/'failed.json').exists():return 'failed'
 if (d/'active.json').exists():return 'running' if Path('/proc',str(read(d/'active.json')['pid'])).exists() else 'inspect'
 if name in {j['id'] for j in read(queue)}:return 'reserved'
 return 'unlisted'
def audit(m,i):
 d=path(m,i);f=ck(m,i);s=selection(m,i);n=int(m[1])
 r=dict(model=m,seed=i,directory=str(d),fit=status(m,i,'fit'),selector=status(m,i,'selection'),panel=status(m,i,'panel'),available_epochs=' '.join(str(e) for e in range(1,6) if (d/f'checkpoints/model_{e}.pth').exists()))
 for c in p.colors:r[c]='existing' if (dest(m,i,c)/'plan_targets.pkl').exists() else status(m,i,c)
 if not f.exists() or not s.exists():return dict(r,gate='awaiting_epoch5_or_selection')
 sel=read(s);h=sha(f);c=load(d/'hydra.yaml');t=c['training'];a=read(d/'data_sampling_audit.json')
 v=sel['checkpoint_metrics']['5'];old=next((x for x in rows(M/'eligibility.csv') if x['model']==m and int(x['seed'])==i),None)
 win=rows(M/'eligibility.csv')[0]['window_hash']
 assert sel['selected_epoch']==5 and 5 in sel['eligible_epochs'] and v['sha256']==h and sel['sample_indices_sha256']==win
 if old:assert old['hash']==h and old['gate']=='pass' and old['window_hash']==win
 assert (t['batch_size'],t['seed'],c['frameskip'],a['window_count'],v['optimizer_steps'])==(32,i,5,1981721,309645)
 assert t['factorial_sigreg_weight']==.01 and t['factorial_inverse_weight']==(.1 if n>=6 else 0) and t.get('inverse_weight',0)==0
 assert c['model']['forward_mode']==('residual' if n%2 else 'direct')
 mode=dict(C='cross_window_random',S='same_window_random',D='default_only')[m[0]]
 assert mode==t['color_pair_mode']==c['env']['dataset']['color_pair_mode']
 expected={x+'->'+y for x in ['default','blue','green'] for y in ['default','blue','green'] if (x!=y if m[0]=='C' else x==y if m[0]=='S' else x==y=='default')}
 counts=collections.Counter()
 for e in range(1,6):
  z=read(d/f'appearance_pairs_epoch_{e}.json');b=z['pair_counts']
  assert z['mode']==mode and set(b)==expected and sum(b.values())==a['window_count'],(m,i,e,b)
  counts.update(b)
 return dict(r,gate='pass',checkpoint=h,config=sha(d/'hydra.yaml'),selection_hash=sha(s),window_hash=win,mode=mode,forward=c['model']['forward_mode'],inv=t['factorial_inverse_weight'],sigreg=t['factorial_sigreg_weight'],configured_epochs=t['epochs'],epoch=5,batch=32,updates=v['optimizer_steps'],init=sha(t['initial_checkpoint']),pairs=json.dumps(dict(counts),sort_keys=True),legacy_all_window=all(gate.cache(m,i,c)[0].exists() for c in ['train',*p.colors]))
def freeze():
 assert not (I/'freeze.json').exists()
 lockplan();frozen()
 tab=[]
 for m,i in cases0:
  try:tab.append(audit(m,i))
  except Exception:
   print(m,i);raise
 write(I/'inventory.csv',tab)
 pin=[I/'PLAN.md',I/'inventory.csv',I/'revisions.txt',I/'changes.txt',U/'actions.py',F/'extend4.py',X/'PLAN_V5.md',X/'colors.csv',X/'bank.json',M/'eligibility.csv',L/'models/observed_delta_inverse.py',L/'train.py',L/'scripts/robustness_suite/analyse.py',Path(ev.base.TARGETS),gate.T/'protocol.json']
 save(I/'freeze.json',dict(time=stamp(),queue=sha(queue),pins={str(t):sha(t) for t in pin},versions={k:md.version(k) for k in ['torch','numpy','scipy','pygame','pymunk']},tasks=ident(ev.tasks),physical=phys))
if __name__=='__main__':freeze()
