"""Cross-check cache identity with FP32 replay and rounded convolution operands."""
from replay28 import *
def rounded(t):
 # Ten explicit mantissa bits, nearest-even rounding. Accumulators remain FP32.
 v=t.view(torch.int32)
 return ((v+4095+((v>>13)&1)) & -8192).view(torch.float32)
def probe(pair):
 m,i=pair
 candidates=rows(M/'block2_residuals.csv')+rows(M/'extra_D7_0_residuals.csv')
 r=max((r for r in candidates if (r['model'],r['seed'])==(m,str(i))),key=lambda r:float(r['endpoint']))
 j,c=int(r['start']),int(r['color']);net,tr=load(m,i)
 b=d.base(j);q=dict(np.load(H/f'scene{j}.npz'))
 ref=d.cache(m,i);z=np.load(ref);x=z[f'1_{j}_{c}'];goal=z[f'goal{j}_{c}'][0]
 hist=H/f'panel_{m}_{i}_{j}.npz';gpu=O/hist.name
 if not gpu.exists():gpu=ref
 def read_y(p):
  if p==ref:return x[1:],goal
  tag=read(p.with_suffix('.json'))
  assert sha(p)==tag['hash'] and sha(path(m,i)/'checkpoints/model_5.pth')==tag['checkpoint'] and tag['scene']==sha(H/f'scene{j}.npz')
  a=np.load(p);return a['y'][c],a['g'][c]
 stored=read_y(gpu);old=read_y(hist) if hist.exists() else (x[1:],goal)
 for im,im0,state in [(q['h'][None,:,c],b['history'][:1,:,c],b['history_states'][:1]),(q['f'][:,c,None],b['future'][:,c,None],b['end'][:,None]),(q['goal'][c][None,None],b['goal_image'][c][None,None],b['goal_state'][None,None])]:
  assert np.array_equal(im,im0)
  aa,ab=[tensor_obs(v,state,tr) for v in (im,im0)]
  assert all(torch.equal(aa[k],ab[k]) for k in aa)
 y,g,h=replay(net,tr,b,q,c,32)
 y8,g8,h8=replay(net,tr,b,q,c,8)
 mx=lambda a,b:float(np.max(abs(a-b)))
 out=dict(model=m,seed=i,start=j,color=c,checkpoint=sha(path(m,i)/'checkpoints/model_5.pth'),reference=sha(ref),rgb_equal=True,tensors_equal=True,dtype=str(aa['visual'].dtype),cpu_autocast=torch.is_autocast_cpu_enabled(),cudnn_default_tf32=torch.backends.cudnn.allow_tf32,matmul_default_tf32=torch.backends.cuda.matmul.allow_tf32,cpu32_vs_H1_history=mx(h,x[0]),cpu32_vs_H1_endpoint=mx(y[0],x[1]),cpu32_vs_H1_prediction=mx(y[1],x[2]),cpu32_vs_H1_goal=mx(g,goal),cpu8_vs_cpu32=mx(y8,y),cpu8_vs_old=mx(y8,old[0]),comparator="GPU_replay" if gpu!=ref else "original_H1",cpu32_vs_comparator=mx(y[0],stored[0][0]),cpu32_vs_comparator_pred=mx(y[1],stored[0][1]))
 k=int(abs(y[0,:,:384]-stored[0][0,:,:384]).max(1).argmax());out['candidate']=k
 img=tensor_obs(q['f'][k:k+1,c,None],b['end'][k:k+1,None],tr)['visual'][:,0]
 target=stored[0][0,k,:384]
 def feature():return net.encoder(net.encoder_transform(img)).numpy().reshape(-1)
 original=feature();out['single_vs_cpu32']=mx(original,y[0,k,:384])
 conv=[v for v in net.encoder.modules() if isinstance(v,torch.nn.Conv2d)]
 for mode in ['all','aligned','bf16','except_first']:
  handles=[]
  for l in conv:
   if mode=='aligned' and l.in_channels%4:continue
   if mode=='except_first' and l is conv[0]:continue
   def hook(layer,args,base):
    cast=rounded if mode!='bf16' else lambda a:a.bfloat16().float()
    return layer._conv_forward(cast(args[0]),cast(layer.weight),layer.bias)
   handles.append(l.register_forward_hook(hook))
  test=feature()
  for hook in handles:hook.remove()
  out[mode+'_max']=mx(test,target)
  out[mode+'_cos']=float(np.dot(test-original,target-original)/(np.linalg.norm(test-original)*np.linalg.norm(target-original)+1e-20))
 for key in ("cpu32_vs_comparator","cpu32_vs_comparator_pred"):out[key]=out.pop(key)
 save(root/f'{m}_{i}_probe.json',out)
 return out
if __name__=='__main__':
 lockplan()
 pairs=[('C4',0),('C5',0),('S6',1),('S6',2),('C6',2),('P50',0),('C7-SG',0),('S7-SG',0),('D7',0),('S7',0),('C7',0),('S6',0),('C6',0)]
 with mp.get_context('fork').Pool(7) as pool:write(M/'backend_probes.csv',pool.map(probe,pairs))
