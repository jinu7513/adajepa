from schedule import *
import tempfile
def tests():
 test_gate()
 r=get(E/'tasks.json')
 assert len(set(t['source'] for t in r))==148 and min(t['distance'] for t in r)>3
 assert len({(t['seed'],t['task']) for t in r})==150
 upstream=get(Q/'freeze.json')['upstream']
 table={s.split('\t',1)[1]:s.split()[2] for s in subprocess.check_output(['git','-C',str(H/'adajepa'),'ls-tree','-r',upstream],text=True).splitlines()}
 verified=[]
 for p in Z.rglob('*'):
  if p.suffix not in ('.py','.yaml'):continue
  b=p.read_bytes();gitsha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()
  assert table[str(p.relative_to(Z))]==gitsha,p
  verified.append(str(p.relative_to(Z)))
 cfg=settings('adaptive',101);assert cfg['planner']['adapt']['lr']==.0005 and cfg['planner']['adapt']['encoder_lr']==.00001
 assert 'adapt' not in settings('frozen',102)['planner']
 cells=[]
 for n in ['release','D0']:
  for mode in targets:
   d=K/f'smoke_{n}_{mode}'
   v=get(d/'outcomes.json')
   b=get(d/'protocol.json')
   assert len(v)==1 and v[0]['iterations']==1 and b['smoke']
   assert b['digest']==sha(checkpoint(n) if n=='release' else F/'smoke/D0/checkpoints/model_1.pth')
   assert (d/'adajepa_losses.csv').exists()==(mode=='adaptive')
   cells.append(dict(checkpoint=n if n=='release' else 'D0 one-update CPU fixture',mode=mode,weight_hash=b['digest'],start=v[0]['start_hash'],goal=v[0]['goal_hash'],status='passed'))
 assert len({(t['start'],t['goal']) for t in cells})==1
 assert len({t['weight_hash'] for t in cells})==2
 save(E/'validation.json',dict(upstream=upstream,upstream_source_files=len(verified),cpu_one_replan=cells,training_inputs=len(get(F/'pinned_files.json')),training_seed=[0],tasks=len(r),distinct_sources=148,gate_tests='thresholds, each below by one, each missing, pilot dependencies passed'))
if __name__=='__main__':tests()
