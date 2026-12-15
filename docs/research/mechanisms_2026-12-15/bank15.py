from local15 import *
import importlib.util,torch
G=B/'fresh_open_loop_5step_20261206'
spec=importlib.util.spec_from_file_location('five',G/'runner.py')
five=importlib.util.module_from_spec(spec);spec.loader.exec_module(five)
five.DEST=V/'rollout';five.DEST.mkdir(exist_ok=True)
five.imports=lambda:None
def bank(j):
 e=read(G/'bank_manifest.json')['starts'][j]
 assert e['id']==j and sha(e['source']['source'])==e['source']['source_sha256']
 f=(G if not j else five.DEST)/'bank'/f'start_{j:03}.npz'
 if not f.exists():five.build_start(e)
 assert sha(f)==read(f.with_suffix('.json'))['sha256']
 b=dict(np.load(f))
 assert len(np.unique(b['actions'],axis=0))==32
 with np.load(five.OLD/f.name) as h:
  np.testing.assert_array_equal(b['full_start'],h['full_start'][0])
  b['goal']=h['goal_image'];b['goal_state']=h['goal_state']
 return b
if __name__=='__main__':
 for j in range(15):
  b=bank(j);print(j,b['future'].shape,flush=True)
