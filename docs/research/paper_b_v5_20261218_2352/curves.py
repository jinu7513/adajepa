from env5 import *
check()
sys.path.insert(0,str(F))
import instrument as obs,features as f,torch
for m in ['S7-SG','C7-SG','S6','C6','C7','S7','P50','P25','P75','P23','Cycle']:
 d=V/'fits'/m if m in ['P23','Cycle'] else directory(m,0)
 for epoch in range(1,6):
  step=epoch*61929;p=d/f'checkpoints/model_{epoch}.pth';out=H/f'curve_{m}_{step}.json'
  if not p.exists() or (K/out.name).exists() or (K/f'observations/{m}/{step}.json').exists():continue
  h=sha(p)
  if out.exists() and read(out)['checkpoint']==h:continue
  cfg=f.a.OmegaConf.load(d/'hydra.yaml')
  model=f.a.load_model(p,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
  ck=torch.load(p,map_location='cpu',weights_only=False)
  assert ck['optimizer_steps']==step
  save(out,dict(model=m,step=step,checkpoint=h,**obs.measure(model)))
  del model,ck
