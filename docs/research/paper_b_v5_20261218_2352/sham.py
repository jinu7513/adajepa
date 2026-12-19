from decision import *
import torch
from planning.objectives import create_objective_fn
def score(red,parallel,goal,step):
 assert red['visual'].shape==parallel['visual'].shape
 x=red['visual'];d=parallel['visual']
 mixed=x.mean(0,keepdim=True)+(d-d.mean(0,keepdim=True))
 torch.testing.assert_close(mixed.mean(0),x.mean(0),rtol=1e-5,atol=1e-6)
 return objective(dict(red,visual=mixed),goal,step)
objective=create_objective_fn(1,2,'staged')
def split(x):return dict(visual=x[...,:384].unsqueeze(-2),proprio=x[...,384:])
if __name__=='__main__':
 torch.manual_seed(1215);z=np.load(cache('S7',0));errors=[]
 for j in range(15):
  d,r=[torch.tensor(z[f'1_{j}_{c}'][2])[:,None] for c in range(2)]
  goal=split(torch.tensor(z[f'goal{j}_1'][0])[None,None].expand(32,1,394))
  red=split(r);a=objective(red,goal,0);b=score(red,red,goal,0);s=score(red,split(d),goal,0)
  errors.append(float((a-b).abs().max()))
  assert torch.equal(a.argsort()[:30],b.argsort()[:30])
  assert np.array_equal(best(s.numpy()),np.array([int(next(t for t in rows(X/'decision_starts.csv') if t['model']=='S7' and t['seed']=='0' and t['start']==str(j))['RD_chosen'])]))
 save(X/'sham.json',dict(starts=15,max_abs=max(errors),elite=30,scope='cached H1 only, no rollout'))
