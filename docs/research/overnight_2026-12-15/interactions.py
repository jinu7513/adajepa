from common15 import *
from eval15 import episodes,colors
pairs=[(0,7)]+[(a,a+b) for b in (1,2,4) for a in range(8) if not a&b]
def contrasts(data,metrics,w):
 records=[]
 for ab,metric,(l,h) in itertools.product(['SD','CD','CS'],metrics,pairs+[(4,7)]):
  # 4,7 represents (5->7)-(4->6)
  diff=(l,h)==(4,7);label='(5-7)-(4-6)' if diff else f'{l}-{h}'
  def cell(m,i):
   if metric=='Red-Default':return data[m,i,'redBlock']-data[m,i,'default']
   return data[m,i,metric]
  present={}
  for i in range(3):
   try:
    mat=np.stack([cell(a+str(b),i) for a in ab for b in ([4,5,6,7] if diff else [l,h])])
    if diff:mat=np.stack([mat[k+2]-mat[k] for k in [0,1,4,5]])
    present[i]=mat
   except KeyError:pass
  for scope in ['matched','0','1','2']:
   g=list(present) if scope=='matched' else [int(scope)] if int(scope) in present else []
   u=dict(contrast=ab,pair=label,Y=metric,scope=scope,seeds=' '.join(map(str,g)),n=len(g),I='NA',sd='NA')
   if g:
    z=np.stack([present[i] for i in g]);x,y,b,d=z.mean(0);v=(y-x)-(d-b);f=(z[:,1]-z[:,0]-z[:,3]+z[:,2]).mean(1)
    lo,hi=ci(w@v)
    u.update(Xlow=x.mean(),Xhigh=y.mean(),Blow=b.mean(),Bhigh=d.mean(),X_effect=(y-x).mean(),B_effect=(d-b).mean(),I=v.mean(),lo=lo,hi=hi,sd=f.std(ddof=1) if len(g)>1 else 'NA',gap_I=-v.mean() if metric=='Red-Default' else '')
   records.append(u)
 return records
def main():
 data={}
 for r in rows('outcomes.csv'):
  v=data.setdefault((r['model'],int(r['seed']),r['color']),[]);assert len(v)==int(r['task']);v.append(int(r['success'])*100.)
 data={k:np.array(v) for k,v in data.items()}
 w=weights(episodes);out=contrasts(data,colors+['Red-Default'],w)
 write('interactions.csv',out);write('seed0.csv',[r for r in out if r['scope']=='0'])
 summary=[]
 for m,c in itertools.product(sorted({k[0] for k in data}),colors+['Red-Default']):
  a=[]
  for i in range(3):
   try:a.append(data[m,i,c] if c!='Red-Default' else data[m,i,'redBlock']-data[m,i,'default'])
   except KeyError:continue
  if a:
   lo,hi=ci(w@np.mean(a,0));summary.append(dict(model=m,color=c,n=len(a),mean=np.mean(a),lo=lo,hi=hi,sd=np.std(np.mean(a,1),ddof=1) if len(a)>1 else 'NA'))
 write('deployment.csv',summary)
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,3,figsize=(14,6),sharey=True,layout='constrained')
 for a,ab in zip(ax,['SD','CD','CS']):
  for k,(met,color) in enumerate(zip(['default','redBlock','Red-Default'],['#627188','#c43242','#157b74'])):
   rr=[r for r in out if r['scope']=='0' and r['Y']==met and r['contrast']==ab]
   for j,r in enumerate(rr):
    if r['n']:a.plot([r['lo'],r['hi']],[j+.2*(k-1)]*2,c=color);a.scatter(r['I'],j+.2*(k-1),s=18,c=color)
   a.plot([],[],c=color,label=met)
  a.set_yticks(range(len(rr)),[r['pair'] for r in rr]);a.axvline(0,c='gray',ls=':');a.set_title(ab[0]+' vs '+ab[1]);a.set_xlabel('Interaction (pp)')
 ax[0].invert_yaxis();ax[0].legend(fontsize=8);fig.suptitle('Seed 0 · matched tasks · episode bootstrap 95% · missing cells blank');fig.savefig('interactions.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
