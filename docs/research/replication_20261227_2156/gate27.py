from common27 import *
sys.path.insert(0,str(X))
import decision as d
from collections import defaultdict
gatefile=M/'block2_preflight.json'
colors=['Default','Red','Violet','Blue','Green',*map(str,range(16))]
required=[(m,i) for i in range(3) for m in ['S6','S7','C6','C7','C4','C5']]+[('S4',0),('S5',0)]
extra=[('D7',i) for i in range(3)]+[(m,0) for m in ['S7-SG','C7-SG','P50']]
def verify():
 g=read(gatefile);lockplan()
 assert g['passed'] is True and g['expected']==g['observed']==20*16*15*32 and g['dry'] and g['time'] and len(g['pins'])>380
 for p,h in g['pins'].items():assert sha(p)==h,p
def one(m,i,pins,report):
 import features as f,torch
 from scripts.transition_geometry.counterfactual import tensor_obs,validate_bank_arrays
 def pin(p):
  if str(p) not in pins:pins[str(p)]=sha(p)
  return pins[str(p)]
 ck=path(m,i)/'checkpoints/model_5.pth';h=pin(ck);cfgp=ck.parent.parent/'hydra.yaml';pin(cfgp)
 cfg=f.a.OmegaConf.load(cfgp)
 r=next((v for v in d.refrows()+rows(N/'mechanism.csv') if (v['model'],v['seed'],v['mode'],v['bank'])==(m,str(i),'joint','H1')),None)
 if r:ref=d.cache(m,i);radius=float(r['radius2'])
 else:
  f.folder=path;f.cp=lambda a,b:path(a,b)/'checkpoints/model_5.pth';f.Z=O;f.gate.cache=lambda *args:(O/'unused',None)
  f.encode(m,i,'cuda');ref=O/f'{m}_{i}.npz';radius=sq(ctr(np.load(ref)['tr'].astype(float))).mean()
 pin(ref);z=np.load(ref);assert radius>0
 reuse=any((t['model'],t['seed'],t['status'])==(m,str(i),'verified') for t in rows(X/'panel_audit.csv'))
 net=None;out=[];seen=set()
 for j in range(15):
  scene=H/f'scene{j}.npz';meta=read(scene.with_suffix('.json'));assert pin(scene)==meta['hash']
  assert [x[0] for x in meta['conditions'][9:]]==colors[5:]
  b=d.base(j);pin(bank/f'start_{j:03}.npz');validate_bank_arrays(b,32,1)
  seen.add(ident([b[k].tobytes() for k in ['history_states','actions','goal_state']]))
  old=H/f'panel_{m}_{i}_{j}.npz';target=old if reuse else O/old.name
  if not hasattr(one,'scenes'):one.scenes=set()
  q=None
  if j not in one.scenes or not target.exists():
   q=dict(np.load(scene))
   for a,v in [(q['h'][:,:2],b['history'][0]),(q['f'][:,:2],b['future']),(q['goal'][:2],b['goal_image'])]:assert np.array_equal(a,v)
   one.scenes.add(j)
  if not target.exists():
   if net is None:
    net=f.a.load_model(ck,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval().cuda()
    tr=f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
   raw=np.concatenate([np.broadcast_to(b['history_actions'],(32,2,10)),b['actions'].reshape(32,1,10)],1)
   act=((torch.tensor(raw,dtype=torch.float32).reshape(32,-1,2)-f.a.ACTION_MEAN)/f.a.ACTION_STD).reshape(32,3,10).cuda()
   def encode(im,s,a):
    return net.encode({k:v.cuda() for k,v in tensor_obs(im,s,tr).items()},a)[:,:,0,:394]
   ys=[];gs=[]
   for c in [0,1,2,7,8,*range(9,25)]:
    x=encode(q['h'][None,:,c],b['history_states'][:1],act[:1]).expand(32,-1,-1)
    full=torch.cat([x,net.encode_act(act)],-1)
    if c==0:aux=full[:,:,384:]
    else:assert torch.equal(aux,full[:,:,384:])
    pred=net.predict(full[:,:,None])[:,-1,0,:394]
    y=encode(q['f'][:,c,None],b['end'][:,None],torch.zeros(32,1,10,device='cuda'))[:,0]
    g=encode(q['goal'][c][None,None],b['goal_state'][None,None],torch.zeros(1,1,10,device='cuda'))[0,0]
    ys.append(torch.stack([y,pred]).cpu().numpy());gs.append(g.cpu().numpy())
   pack(target,y=np.array(ys),g=np.array(gs));save(target.with_suffix('.json'),dict(hash=sha(target),checkpoint=h,scene=meta['hash'],code=sha(__file__)))
  tag=read(target.with_suffix('.json'));assert tag['hash']==pin(target) and tag['scene']==meta['hash'] and tag['checkpoint']==h
  if not reuse:assert tag['code']==sha(__file__)
  both=[('current',target)]
  if old.exists() and not reuse:both.insert(0,('historical',old))
  for stage,file in both:
   with np.load(file) as a:y=a['y'].astype(float);g=a['g'].astype(float)
   assert y.shape==(21,2,32,394) and g.shape==(21,394) and np.isfinite(y).all() and np.isfinite(g).all()
   for c in (0,1):
    ref0=z[f'1_{j}_{c}'];diff={};passed=True
    for name,val,v in [('endpoint',y[c,0],ref0[1]),('prediction',y[c,1],ref0[2]),('goal',g[c],z[f'goal{j}_{c}'][0])]:
     diff[name]=float(abs(val-v).max());passed &= np.allclose(val,v,rtol=1e-7,atol=.002)
    report.append(dict(model=m,seed=i,start=j,color=c,stage=stage,**diff,passed=passed))
  yy=y[:,:,:,:384];t=ctr(yy);default=t[0,0];a0=sq(default).sum()
  for c,name in enumerate(colors):
   r,p=t[c];delta=r-default;err=p-t[0,1]-delta
   a=sq(delta).sum();e=sq(err).sum();en=sq(r).sum();loss=sq(p-r).sum()
   out.append(dict(model=m,seed=i,start=j,color=name,n=32,B=radius,sumA=a,sumE=e,D=a0,R=en,loss=loss,A=a/32/radius,E=e/32/radius,U_D=d.ratio(a,a0),tracking=d.ratio(e,a),response=d.ratio(loss,en),zero=int(min(a,en,a0)==0),mean_offset=sq((yy[c,0]-yy[0,0]).mean(0))/radius))
 assert len(seen)==15
 return out
def run(cells,primary):
 lockplan();import torch,traceback
 torch.set_grad_enabled(False);torch.set_num_threads(1)
 pins={str(k):sha(k) for k in [M/'PLAN.md',Path(__file__),X/'colors.csv',X/'bank.json',N/'features.py',X/'panel_audit.csv',X/'decision.py']}
 report=[];failed={};data=[]
 for m,i in cells:
  try:
   a=one(m,i,pins,report)
   assert all(v['passed'] for v in report if (v['model'],v['seed'],v['stage'])==(m,i,'current')),'anchor mismatch'
   write(O/f'metric_{m}_{i}.csv',a);data+=a
   print(m,i,'pass',flush=True)
  except Exception:failed[f'{m}_{i}']=traceback.format_exc();traceback.print_exc()
 stem='block2' if primary else 'extra_'+cells[0][0]+'_'+str(cells[0][1])
 write(M/f'{stem}_residuals.csv',report)
 gate=dict(time=stamp(),pins=pins,expected=len(cells)*16*15*32,observed=sum(v['n'] for v in data if v['color'].isdigit()),failures=failed,passed=False,dry=False,max_abs=max([max(v[k] for k in ['endpoint','goal','prediction']) for v in report if v['stage']=='current'] or [0]))
 if not failed:
  if primary:
   def val(m,c):return np.mean([v['A'] for v in data if v['seed']==0 and v['model']==m and v['color']==c])
   js=lambda c:sum(k*val('S'+str(j),c) for j,k in zip(range(4,8),[1,-1,-1,1]))
   gate.update(JS_Red=js('Red'),JS_panel=np.mean([js(c) for c in colors[5:]]))
   gate['dry']=bool(abs(js('Red')-.147)<.001 and np.isfinite(gate['JS_panel']))
  gate['passed']=gate['observed']==gate['expected'] and (not primary or gate['dry'])
 save(M/f'{stem}_preflight.json',gate)
 if primary and gate['passed']:verify()
 return gate['passed']
if __name__=='__main__':
 if sys.argv[1]=='verify':verify()
 elif sys.argv[1]=='primary':assert run(required,True)
 elif sys.argv[1]=='extra':assert run(extra,False)
 else:assert run([(sys.argv[1],int(sys.argv[2]))],False)
