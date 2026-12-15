from common15 import *
C=['default','blue','green']
levels={'S7':0,'P25':.25,'P50':.5,'P75':.75,'C7':1}
def draw(seed,epoch,episode,start,p):
 key=f'{int(seed)}:{int(epoch)}:{int(episode)}:{int(start)}'.encode()
 h=int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),'big')%3
 u=int.from_bytes(hashlib.blake2b(key,digest_size=8,person=b'pair15').digest(),'big')
 return C[h],C[(h+1+(u&1))%3 if (u>>1)<p*2**63 else h]
def patch(p):
 from datasets.pusht_dset import ColorPairPushTDataset as Cls
 def pair(self,episode,start):
  assert list(self.color_domains)==C and self.color_pair_mode=='same_window_random'
  return draw(self.color_seed,self.epoch_shared.value,episode,start,p)
 Cls.pair_for=pair
def check(count,p):
 n=sum(count.values());mat=np.array([[count.get(x+'->'+y,0) for y in C] for x in C])
 assert mat.sum()==n and n>0
 for a in [mat.sum(0),mat.sum(1)]:assert max(abs(a-n/3))<6*math.sqrt(n*2/9)
 mismatch=n-int(mat.trace())
 for x in range(3):
  for y in range(3):
   q=(1-p)/3 if x==y else p/6
   assert abs(mat[x,y]-n*q)<=6*math.sqrt(n*q*(1-q))
 assert abs(mismatch-p*n)<=6*math.sqrt(n*p*(1-p))
 return dict(n=n,p=p,realized=mismatch/n,**{a+'_'+b:int(mat[i,j]) for i,a in enumerate(C) for j,b in enumerate(C)})
def counts(m):
 return [dict(model=m,epoch=e,**check(read(folder(m)/f'appearance_pairs_epoch_{e}.json')['pair_counts'],levels.get(m,0))) for e in range(1,6)]
if __name__=='__main__':
 import torch,collections
 from datasets.pusht_dset import ColorPairPushTDataset as Cls
 from datasets.img_transforms import default_transform
 from datasets.traj_dset import TrajSlicerDataset
 from omegaconf import OmegaConf as OC
 orig=Cls.pair_for
 cfg=OC.load(folder('S7')/'hydra.yaml')
 d=Cls(color_domains=C,color_pair_mode='same_window_random',data_path=cfg.env.dataset.data_path+'/train',n_rollout=10,transform=default_transform())
 np.random.seed(0);ds=TrajSlicerDataset(d,4,5);d.set_epoch(1)
 from decord import VideoReader
 result=[]
 for p in [0,.25,.5,.75,1]:
  patch(p)
  cnt=collections.Counter('->'.join(d.pair_for(i//90,i%90)) for i in range(20000))
  result.append(check(cnt,p))
  a,b=[next(iter(torch.utils.data.DataLoader(ds,batch_size=8,num_workers=w))) for w in (0,2)]
  if p==0:base=a
  for key in ('visual','visual_target','proprio'):assert torch.equal(a[0][key],b[0][key])
  for k in [1,2]:assert torch.equal(a[k],base[k]) and torch.equal(a[k],b[k])
  for k in ['proprio','visual']:assert torch.equal(a[0][k],base[0][k])
  for i,(ep,t,end) in enumerate(ds.slices[:8]):
   pair=d.pair_for(ep,t)
   if p==0:assert pair==orig(d,ep,t)
   for k,col in zip(['visual','visual_target'],pair):
    v=VideoReader(str(d._paired_path(ep,col)),num_threads=1).get_batch(range(t,end,5))
    torch.testing.assert_close(d.transform(v.permute(0,3,1,2)/255.),a[0][k][i],atol=1e-5,rtol=1e-5)
  print('decoded OK',p,flush=True)
 write('simulated.csv',result)
 write('endpoints.csv',counts('S7')+counts('C7'))
 save('pair_test.json',dict(decoded=8,workers=[0,2],draws=20000,script=sha(__file__),passed=True))
