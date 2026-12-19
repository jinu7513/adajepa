from env5 import *
check()
sys.path.insert(0,str(F))
v=(F/'paths4.py').read_text().split("if which=='source':")[0]
v=v.replace("K/f'path_", "out5/f'path_").replace('torch.set_num_threads(2)','torch.set_num_threads(1)')
extra="""
 report['separate']=[]
 for reg in ('C','S'):
  on0=av(visual(f[...,:384]+v),reg)
  sg0=av(visual(f[...,:384]+v.detach()),reg)
  assert torch.equal(on0,sg0)
  pp=list(net.predictor.parameters())
  p0=flat(on0,pp);p1=flat(sg0,pp)
  assert torch.equal(p0,p1)
  t=flat(on0,ps)-flat(sg0,ps)
  rr=dict(regime=reg,skip=norm(t),production=norm(t)*2/394,total=norm(raw[reg+'ON']),fraction=norm(t)*2/394/max(norm(raw[reg+'ON']),1e-20),predictor_error=norm(p0-p1))
  for key,grad,val in [('app',gv,va),('state',gs,vs)]:
   den=float(val.detach());d=dot(grad,t)
   rr.update({key+'_dot':d,key+'_cos':d/max(norm(grad)*norm(t),1e-20),key+'_value':den,key+'_rate':-d/max(den,1e-12),key+'_tiny':int(den<1e-10)})
  rr['difference']=rr['app_rate']-rr['state_rate']
  report['separate'].append(rr)
"""
v=v.replace(' finite=[]',extra+'\n finite=[]')
g5=dict(__file__=str(X/'gradients.py'),out5=H)
exec(v,g5)
run5=g5['run']
run5('source',0,g5['g']['src'],False)
for tag in ['C7-ref','C7-SG','S7-SG','S7-ref']:
 for p in sorted((K/'observations'/tag).glob('*.pt')):
  assert read(p.with_suffix('.json'))['archive']==sha(p)
  run5(tag,int(p.stem),p,True)
for tag in ['C7','S7','C7-SG','S7-SG']:
 for e in [1,3,5]:
  p=directory(tag,0)/f'checkpoints/model_{e}.pth'
  if p.exists():run5(tag,61929*e,p,False)
