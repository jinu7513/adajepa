from design import *
t={(r['model'],r['seed']):r for r in rows(here/'trajectory.csv') if r['step']=='309645'}
out=[]
for i in '01':
 for suffix in ['-SG','-late']:
  for k in ['F','app','state','transition','action','offset_raw','response_D','response_R']:
   def change(q):
    if (q+suffix,i) in t:return float(t[q+suffix,i][k])-float(t[q,i][k])
   a,b=change('S7'),change('C7')
   if (a,b)!=(None,None):out.append(dict(seed=i,mode=suffix,metric=k,D_S=a,D_C=b,D_pair=b-a if None not in (a,b) else None))
write(here/'final_effects.csv',out)
for m,i in t:
 if m not in conditions:continue
 f=t[m,i];assert abs(float(f['F'])-float(f['app'])/float(f['total']))<1e-9
 for k,a,b in [('response_D','lossD','D'),('response_R','lossR','R'),('tracking','tracking_loss','offset')]:
  assert np.isclose(float(f[k]),float(f[a])/float(f[b]))
for a in rows(here/'control_minus_on.csv'):
 assert t[a['model'],a['seed']]['hash']==a['checkpoint']
for a in rows(here/'deployment_join.csv'):
 if a['color']=='Default':continue
 assert np.isclose(float(a['response']),float(a['L_sum'])/float(a['R_sum']))
 assert np.isclose(float(a['tracking']),float(a['E0_sum'])/float(a['A0_sum']))
