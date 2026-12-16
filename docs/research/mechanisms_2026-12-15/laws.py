from local15 import *
import pair15
from collections import Counter
from datasets.pusht_dset import ColorPairPushTDataset as D
original=D.pair_for
names=['C7-SG','S7-SG','C7-ref','S7-ref','P23','Cycle']
def pair(self,i,t,mode):
 a,b=original(self,i,t)
 if mode=='P23':return pair15.draw(self.color_seed,self.epoch_shared.value,i,t,2/3)
 if mode=='Cycle':return a,pair15.C[(pair15.C.index(a)+1)%3]
 return a,b
def install(mode):
 assert mode in names
 D.pair_for=lambda obj,i,t:pair(obj,i,t,mode)
def validate(m,c):
 d={a+'->'+b:c.get(a+'->'+b,0) for a in pair15.C for b in pair15.C}
 assert sum(d.values())==sum(c.values())
 if m!='Cycle':
  return pair15.check(d,2/3 if m=='P23' else int(m.startswith('C')))
 n=sum(c.values())
 for i,a in enumerate(pair15.C):
  assert abs(d[a+'->'+pair15.C[(i+1)%3]]-n/3)<6*math.sqrt(2*n/9)
  for j,b in enumerate(pair15.C):
   if j!=(i+1)%3:assert d[a+'->'+b]==0
 return dict(n=n,p=1,realized=1,**{k.replace('->','_'):v for k,v in d.items()})
def audit(m,d):
 ans=[]
 for e in range(1,6):
  q=read(d/f'appearance_pairs_epoch_{e}.json')
  r=validate(m,q['pair_counts']);assert r['n']==1981721
  ref=read(folder('C7' if m.startswith('C') else 'S7')/f'appearance_pairs_epoch_{e}.json')
  def sources(x):return [sum(n for k,n in x.items() if k.startswith(a+'->')) for a in pair15.C]
  assert all(sources(v)==sources(ref['per_episode_pair_counts'][k]) for k,v in q['per_episode_pair_counts'].items())
  if m not in ('P23','Cycle'):assert q['pair_counts']==ref['pair_counts']
  ans.append(dict(model=m,epoch=e,**r))
 return ans
if __name__=='__main__':
 import torch
 from datasets.img_transforms import default_transform
 from datasets.traj_dset import TrajSlicerDataset
 from omegaconf import OmegaConf
 cfg=OmegaConf.load(folder('S7')/'hydra.yaml')
 d=D(color_domains=pair15.C,color_pair_mode='same_window_random',data_path=cfg.env.dataset.data_path+'/train',n_rollout=6,transform=default_transform())
 np.random.seed(0);ds=TrajSlicerDataset(d,4,5);ans=[]
 for m in names:
  d.color_pair_mode='cross_window_random' if m.startswith('C') else 'same_window_random';install(m)
  for e in range(1,6):
   d.set_epoch(e);cnt=Counter()
   for k in range(20000):
    a,b=d.pair_for(k//80,k%80)
    assert a==original(d,k//80,k%80)[0]
    cnt[a+'->'+b]+=1
   ans.append(dict(model=m,epoch=e,**validate(m,cnt)))
  x,y=[next(iter(torch.utils.data.DataLoader(ds,batch_size=6,num_workers=w))) for w in (0,2)]
  for key in x[0]:torch.testing.assert_close(x[0][key],y[0][key])
  if not m in ['P23','Cycle']:continue
  for j,(episode,start,end) in enumerate(ds.slices[:6]):
   a,b=d.pair_for(episode,start)
   from decord import VideoReader
   for key,col in [('visual',a),('visual_target',b)]:
    fr=VideoReader(str(d._paired_path(episode,col)),num_threads=1).get_batch(range(start,end,5))
    torch.testing.assert_close(d.transform(fr.permute(0,3,1,2)/255),x[0][key][j])
 write('law_checks.csv',ans)
 save('law_test.json',dict(passed=True,sha=sha('laws.py'),draws=20000,epochs=5,workers=[0,2]))
