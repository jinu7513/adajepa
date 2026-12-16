from v3 import *
from collections import defaultdict
def groups(a,cols):
 d=defaultdict(list)
 for r in a:d[tuple(r[k] for k in cols.split())].append(r)
 return d
def mean(a,k):return float(np.mean([float(x[k]) for x in a]))
def pool(a,cols,ks,path):
 out=[]
 for key,r in groups(a,cols).items():
  out.append(dict(**dict(zip(cols.split(),key)),n=len(r),**{k:mean(r,k) for k in ks.split()}))
 write(path,out)
def paired(a,cols,metrics,path,seed='seed',unit='start'):
 w=weights(range(15));out=[]
 for key,r in groups(a,cols).items():
  ids=dict(zip(cols.split(),key))
  for name in metrics:
   num,den=name.split('/') if '/' in name else (name,None)
   v=[]
   for _,rs in groups(r,seed).items():
    rs.sort(key=lambda x:int(x[unit]));assert [int(x[unit]) for x in rs]==list(range(15))
    get=lambda k:np.array([float(t[k]) for t in rs])
    v.append((get(num),get(den) if den else np.ones(15)))
   x,y=np.array(v).transpose(1,0,2)
   estimate=lambda z:((x@z.T)/(y@z.T)).mean(0)
   lo,hi=ci(estimate(w));loo=estimate(1-np.eye(15));mu=estimate(np.ones(15))
   out.append(dict(**ids,metric=name,mean=mu,seed_n=len(x),lo=lo,hi=hi,without0=loo[0],loo_min=loo.min(),loo_max=loo.max()))
 write(path,out)
paired(rows('tracking_starts.csv'),'model bank basis k',['A','P','E','K','ER','ED','E/A','ER/red','ED/default','swap/red'],'tracking_mean.csv')
if Path('violet.csv').exists():paired(rows('violet.csv'),'model',['A','P','E','E/A','native/power'],'violet_mean.csv')
dec=rows('decisions.csv')
for r in dec:r['id']=r['training_seed'] if r['mode']=='joint' else r['fresh_seed']
for key,g in groups(dec,'model mode id H start color').items():
 base=next(x for x in g if x['intervention']=='native')
 for x in g:
  for k in ['regret','block']:x[k+'_diff']=float(x[k])-float(base[k])
paired(dec,'model mode H color intervention',['regret','block','changed','margin','regret_diff','block_diff'],'ranking.csv','id')
pool(rows('subspaces.csv'),'model color space','actual pred share pred_share error NSE cos','subspace_means.csv')
if Path('perturb.csv').exists():pool(rows('perturb.csv'),'model color space scale','response_change error regret','perturb_means.csv')
pool([r for r in rows('adam.csv') if r['condition']=='D'],'kind optimizer','probe_app_dot probe_state_dot probe_app_change probe_state_change probe_app_relative probe_state_relative probe_selective local4_selective','adam_summary.csv')
out=[]
for key,r in groups(rows('initialization.csv'),'mode channel coordinate source target').items():
 d={k:mean(r,k) for k in ['direct','residual','copy','f2','z2','dot']}
 safe=lambda a,b:a/b if b>0 else 'NA'
 out.append(dict(**dict(zip('mode channel coordinate source target'.split(),key)),batches=len(r),**d,Qd=safe(d['direct'],d['copy']),Qr=safe(d['residual'],d['copy']),ratio=math.sqrt(d['f2']/d['z2']) if d['z2'] else 'NA',cos=safe(d['dot'],math.sqrt(d['z2']*d['residual']))))
write('initialization_summary.csv',out)
cells={(r['model'],r['color']):r for r in rows('deployment_summary.csv') if r['training_seed']=='0'}
idx={(r['model'],r['color'],r['probe']):r for r in rows('actions.csv') if r['control']=='-1'}
mech={(r['model'],r['bank']):r for r in rows(N/'mechanism.csv') if r['mode']=='joint' and r['seed']=='0'}
curves={(r['model'],r['color']):r for r in rows('learning_curves.csv') if r['epoch']=='5'}
factor={}
for m,c in cells:
 if c not in ['default','redBlock'] or (m,c,'delta') not in idx:continue
 a=idx[m,c,'delta'];d=cells[m,c];b=mech.get((m,'H1'),{});v=mech.get((m,'temporal'),{});z='D' if c=='default' else 'R'
 r=dict(success=float(d['percent']),R2=float(a['R2']),block_R2=float(idx[m,c,'block_delta']['R2']),state=float(a['variance']),motion=float(a['copy']))
 for name,row,k in [('NSE',b,z+'NSE'),('cos',b,z+'cos'),('action',b,z+'energy'),('Q',v,z+'Q'),('Qden',v,z+'transition'),('tracking',b,'NSE'),('energy',b,'A')]:
  if k in row:r[name]=float(row[k])
 if (m,c) in curves:r['fixed_action']=float(curves[m,c]['action'])
 factor[m,c]=r
write('factorial.csv',[dict(model=m,color=c,gate=cells[m,c]['gate'],**r) for (m,c),r in factor.items()])
out=[]
for g,c,pair in itertools.product('DCS',['default','redBlock'],['04','15','26','37','46','57','45','67','4567']):
 ids=[g+i for i in pair]
 if not all((m,c) in factor for m in ids):continue
 t=[factor[m,c] for m in ids];co=[-1,1] if len(t)==2 else [1,-1,-1,1]
 out.append(dict(regime=g,color=c,pair=pair,gate_pass=all(cells[m,c]['gate']=='pass' for m in ids),**{k:sum(v*a[k] for a,v in zip(t,co)) for k in t[0] if all(k in u for u in t)}))
write('factorial_effects.csv',out)
