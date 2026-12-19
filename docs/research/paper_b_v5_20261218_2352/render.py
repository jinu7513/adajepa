from env5 import *
check()
sys.path.insert(0,str(F))
import scenes as s
s.conditions.extend([('blue','agent'),('green','agent')])
for r in rows(X/'colors.csv'):
 s.colors[r['id']]=list(bytes.fromhex(r['hex'][1:]))
 s.conditions.append((r['id'],'agent'))
for j in range(15):
 p=H/f'scene{j}.npz'
 b,r=s.original(j)
 sig=ident([sha(X/'colors.csv'),r['bank_sha256'],sha(__file__),sha(F/'scenes.py')])
 if p.exists() and p.with_suffix('.json').exists() and read(p.with_suffix('.json'))['sig']==sig:continue
 assert sha(r['source'])==r['source_sha256']
 trace=dict(np.load(r['source']));t=r['origin_control'];frames=[]
 for i,act in enumerate([*b['actions'],trace['actions'][t:t+15]]):
  s.g['keep']=i==0
  o=s.g['branch'](trace,t,act,r['seed'])
  np.testing.assert_array_equal(o['full_start'],b['full_start'][0])
  np.testing.assert_array_equal(o['end'],b['end'][i] if i<32 else b['goal_state'])
  np.testing.assert_array_equal(o['future'][:2],b['future'][i] if i<32 else b['goal_image'])
  if i==0:
   h=o['history'];np.testing.assert_array_equal(h[:,:2],b['history'][0])
   np.testing.assert_array_equal(o['history_states'],b['history_states'][0])
  frames.append(o['future'])
 a=np.stack(frames)
 for k,(c,_) in enumerate(s.conditions):
  assert np.any(np.all(a[:,k]==s.colors[c],axis=-1)),c
 pack(p,h=h,f=a[:-1],goal=a[-1])
 save(p.with_suffix('.json'),dict(sig=sig,hash=sha(p),conditions=s.conditions))
 print(j)
