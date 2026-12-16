from local15 import *
import eval15 as ev
from omegaconf import OmegaConf as OC
from contextlib import contextmanager
def candidates():
 for r in rows(R/'research_status_2026-12-02/deployment_cells.csv'):
  if r['model'] in ('D7','C7','S7') and r['adaptive']=='False' and r['condition'] in ev.base.COLORS and r['planner']=='cem' and r['source']:
   yield r['model'],int(r['training_seed']),r['condition'],Path(r['source'])
 for p in V.glob('off/*/attempt*/verified.json'):
  j=read(p);yield j['model'],j['seed'],j['color'],p.parent
def verify(m,i,c,p):
 cfg=OC.load(p/'.hydra/config.yaml')
 for k,v in ev.base.SETTINGS.items():
  if k in ['planner.adapt.steps','planner.adapt.lr']:v=0
  assert OC.select(cfg,k)==v,(k,OC.select(cfg,k),v)
 assert cfg.seed==100 and cfg.planner.adapt.pair_episode_rng and cfg.planner.adapt.probe_feedback and not cfg.ood_corruption
 assert Path(cfg.ckpt_base_path).resolve()==folder(m,i).resolve() and OC.load(folder(m,i)/'hydra.yaml').env.dataset.normalize_action
 assert Path(cfg.eval_data_path)==ev.base.TARGETS and cfg.planner.sub_planner.target.endswith('CEMPlanner') and cfg.planner._target_.endswith('AdaJEPAMPCPlanner')
 assert (OC.select(cfg,'env_kwargs_override.color') in ['Red','redBlock'])==(c=='redBlock')
 assert ev.base.physical_targets(p/'plan_targets.pkl')==ev.physical[c]
 if (p/'complete.json').exists():
  q=read(p/'complete.json')
  assert q['checkpoint_sha256']==ev.checkpoint(m,i) and q['episodes']==50 and q['epoch']==5
  assert q.get('adapt_steps',0)==0
 else:
  q=read(p/'immutable.json')
  assert q['same'] and q['updates']==0 and q['checkpoint']==ev.checkpoint(m,i)
 assert not (p/'adajepa_losses.csv').exists() or len((p/'adajepa_losses.csv').read_text().splitlines())<=1
 return np.array(list(ev.base.terminal_outcomes(p).values()),int)
def run():
 w=weights(ev.episodes);on={(r['model'],int(r['seed']),r['color']):np.array(list(map(int,r['outcome_bits']))) for r in rows('on.csv')}
 out=[];seen={};rej=[]
 for m,i,c,p in candidates():
  if not (p/'per_iter_logs.json').exists():continue
  try:x=verify(m,i,c,p)
  except Exception as e:rej.append([str(p),repr(e)]);continue
  key=m,i,c
  if key in seen:np.testing.assert_equal(seen[key],x);continue
  seen[key]=x;y=on[key];lo,hi=ci(w@(100*(x-y)))
  out.append(dict(model=m,seed=i,color=c,off=int(x.sum()),on=int(y.sum()),off_only=int(sum(x>y)),on_only=int(sum(x<y)),pp=100*(x-y).mean(),lo=lo,hi=hi,off_bits=''.join(map(str,x)),checkpoint=ev.checkpoint(m,i),path=p,check='runtime_hash' if (p/'immutable.json').exists() else 'legacy_step_zero'))
 write('off.csv',out);save('off_rejected.json',rej)
 diffs=[]
 for m,c in itertools.product(['S7','C7','D7'],ev.base.COLORS):
  for ref in ['ON','D7']:
   if ref==m:continue
   a=[(seen[m,i,c]-(on[m,i,c] if ref=='ON' else seen[ref,i,c]))*100 for i in range(3) if (m,i,c) in seen and (ref=='ON' or (ref,i,c) in seen)]
   if a:
    z=np.mean(a,0);lo,hi=ci(w@z);diffs.append(dict(model=m,color=c,minus=ref,n=len(a),pp=z.mean(),lo=lo,hi=hi,sd=np.std(np.mean(a,1),ddof=1) if len(a)>1 else 'NA'))
 write('off_contrasts.csv',diffs)
 print(len(out),'reused',rej)
if __name__=='__main__':run()
