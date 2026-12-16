from v3 import *
import features as f,torch,inspect
from scripts.transition_geometry import counterfactual as cf
from datasets.img_transforms import default_transform
tr=default_transform()
cs=['#778899','#003D99','#006B3C','Red']
g=vars(cf).copy();src=inspect.getsource(cf.render_pair).replace("['#778899','Red']",repr(cs))
exec(src,g);exec(inspect.getsource(cf.branch),g)
assert cs[:3]==list(__import__('gate').colors.values())[:3]
p=D/'palette_v3.pt'
if not p.exists():
 ts=[dict(np.load(x)) for x in sorted(f.a.REPLAYS.glob('train_*.npz'))[:8]]
 allb=[]
 for j,t in enumerate(ts):
  branches=[g['branch'](t,35,u['actions'][35:40],152+j) for u in ts]
  assert all(np.array_equal(b['full_start'],branches[0]['full_start']) for b in branches)
  allb.append(np.concatenate([branches[0]['history'],np.stack([b['future'] for b in branches])]))
 x=torch.tensor(np.stack(allb)).permute(0,1,2,5,3,4)
 x=tr(x.flatten(0,2).float()/255).reshape(8,11,4,3,224,224)
 torch.testing.assert_close(x[:4,3:,0],torch.load(V/'probe.pt',weights_only=True)[1])
 torch.save(x,D/'tmp.pt');(D/'tmp.pt').replace(p)
x=torch.load(p,weights_only=True)
def energy(x):return sq(x).mean()
out=[];part=int(sys.argv[1]) if len(sys.argv)>1 else -1;counter=0
if part==-2:sys.exit()
for m in ['S0','C1','C3','C5','C7','S7','D1','D5']+[r+str(i) for r in 'CDS' for i in range(8) if r+str(i) not in ('S0','C1','C3','C5','C7','S7','D1','D5')]:
 for e in (3,5):
  ck=folder(m)/f'checkpoints/model_{e}.pth'
  if not ck.exists():continue
  counter+=1
  if part>=0 and (counter-1)%6!=part:continue
  k=D/f'palette_correct_{m}_{e}.json'
  if not k.exists():
   cfg=f.a.OmegaConf.load(folder(m)/'hydra.yaml')
   net=f.a.load_model(ck,cfg,1,torch.device('cpu')).eval()
   z=torch.cat([net.encoder(net.encoder_transform(b)).reshape(len(b),384) for b in x.flatten(0,2).split(12)]).reshape(8,11,4,384).numpy().astype(float)
   y=z[:,:3];q=[]
   for name,idx in [('palette',[0,1,2]),('paired',[0,3])]+[(c,[i]) for i,c in enumerate(['default','blue','green','redBlock'])]:
    u=y[:,:,idx];v=u.mean(2);a=energy(u-v[:,:,None]);s=energy(v-v.mean((0,1)));tot=energy(u-u.mean((0,1,2)))
    assert np.isclose(a+s,tot)
    act=z[:,3:,idx]
    q.append(dict(model=m,seed=0,step=e*61929,epoch=e,color=name,app=a,state=s,total=tot,fraction=a/tot if tot else 'NA',temporal=energy(np.diff(u,axis=1)),action=energy(act-act.mean(1,keepdims=True)),origin=energy(u),rank=rank(u) if tot>1e-10 else 'NA',checkpoint=sha(ck)))
   save(k,q);print(m,e,flush=True)
  out.extend(read(k))
  if part<0:write('learning_curves.csv',out)
