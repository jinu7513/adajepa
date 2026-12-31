from design import *
def extra(d):
 out=[]
 for t in rows(X/'panel_audit.csv'):
  m=t['model'];i=int(t['seed'])
  if m!='D6' or t['status']!='verified' or (m,i,'Red') in d:continue
  ref={r['color']:r for r in rows(X/'color_results.csv') if r['model']==m and int(r['seed'])==i}
  for j in range(15):
   file,meta=panel(m,i,j)
   if j==0:h=sha(path(m,i)/"checkpoints/model_5.pth")
   assert meta["checkpoint"]==h
   z=ctr(np.load(file)['y'][...,:384].astype(float))
   for k,c in enumerate(['Default','Red','Violet','Blue','Green',*map(str,range(16))]):
    if c not in ref or (c!='Red' and not c.isdigit()):continue
    r,pred=z[k];a=r-z[0,0];e=pred-z[0,1]-a
    row=dict(model=m,seed=i,start=j,color=c,sumA=sq(a).sum(),sumE=sq(e).sum(),D=sq(z[0,0]).sum(),R=sq(r).sum(),B=ref[c]['B'])
    d[m,i,c].append(row);out.append(row)
  for c in ['Red',*map(str,range(16))]:
   sub=d[m,i,c]
   for key,raw in [('A','sumA'),('E','sumE')]:
    assert np.isclose(sum(r[raw] for r in sub)/480/float(ref[c]['B']),float(ref[c][key]))
 if out:write(here/'extra_starts.csv',out)
