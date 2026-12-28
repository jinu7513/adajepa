from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CAD2D9','axes.titleweight':'bold','axes.titlelocation':'left','pdf.fonttype':42,'font.family':'DejaVu Sans','axes.labelcolor':'#243749','text.color':'#142E45','xtick.color':'#354656','ytick.color':'#354656'})
ink=['#5F6476','#0072AE','#C35216'];sym=['o','s','^']
def finish(fig,d,name):
 for ext in ['pdf','png']:fig.savefig(d/(name+'.'+ext),dpi=200,bbox_inches='tight')
 plt.close(fig)
def deployment(data,d):
 fig,axes=plt.subplots(4,3,figsize=(10,8),layout='constrained',sharex=True,sharey='row')
 order=['Default','Red','0','4','8','12']
 for n,m in enumerate(models):
  for l,(t,label) in enumerate([('percent','Success (%)'),('rho','Observed retention'),('rho_hat','Predicted retention'),('response','Response NSE')]):
   ax=axes[l,n]
   for i in range(3):
    by={r['color']:r[t] for r in data if r['model']==m and int(r['seed'])==i}
    x=np.arange(6)+.16*(i-1)
    a=[float(by[k]) if by[k] not in [None,''] else np.nan for k in order]
    ax.scatter(x,a,marker=sym[i],c=ink[n],s=21,label=f'Seed {i}')
    if l==0:
     for j,val in enumerate(a):
      if not np.isfinite(val):ax.scatter(x[j],50,marker='x',s=14,c='#A1A8B0')
   if not l:ax.set_ylim(-4,104);ax.set_title(m,color=ink[n])
   else:ax.axhline(1,color='#818B98',lw=.65,ls='--');ax.set_ylim(bottom=0)
   if not n:ax.set_ylabel(label)
   ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
   ax.set_xticks(range(6),['Def','Red','0','4','8','12'])
 axes[0,2].legend(ncol=3,fontsize=7,loc='lower right',frameon=False)
 fig.suptitle('Matched control and frozen H1 diagnostics    /    Gray crosses mark pending cells',fontsize=12,fontweight='bold')
 finish(fig,d,'fig3_deployment')
def plots():
 data={(r['model'],r['color'],r['metric']):r for r in rows(out/'intervals.csv') if r['seed']=='mean'}
 order=['Default','Red']+[str(i+v) for i in range(8) for v in [0,8]]
 fig,axs=plt.subplots(4,1,figsize=(10,7.6),layout='constrained',sharex=True)
 for l,(a,t,title) in enumerate(zip(axs,['rho','rho_hat','tracking','response'],['Observed energy retention','Predicted energy retention','Tracking NSE','Response NSE'])):
  for j in range(2,18,4):a.axvspan(j-.5,j+1.5,color='#EDF2F6',zorder=-3)
  for n,m in enumerate(models):
   get=lambda f:np.array([float(data.get((m,k,t),{}).get(f,'nan')) for k in order])
   x=np.arange(18)+.18*(n-1)
   a.vlines(x,get('lo'),get('hi'),lw=1,color=ink[n])
   a.scatter(x,get('value'),marker=sym[n],color=ink[n],s=17,label=m)
  a.axhline(1,c='#7B8492',ls='--',lw=.75);a.set_title(title,fontsize=10)
  a.set_xlim(-.6,17.6);a.grid(axis='y',alpha=.2)
  if l==3:a.set_yscale('log');a.set_yticks([.2,.5,1,2,5,10],['.2','.5','1','2','5','10'])
  else:a.set_ylim(bottom=0)
 axs[0].legend(loc='upper right',ncol=3,frameon=False,bbox_to_anchor=(1,1.23))
 axs[-1].set_xticks(range(18),['Def','Red']+order[2:])
 axs[-1].set_xlabel('Color ID   /   Hue pairs ordered by HSV Value (0.60, 0.90)')
 fig.suptitle('PushT action responses    /    Three-seed means and paired 95% intervals',fontweight='bold')
 finish(fig,out,'fig1_retention')
 probe={(r['model'],r['color'],r['target'],r['mode']):float(r['value']) for r in rows(out/'probe_summary.csv') if r['seed']=='mean' and r['group']=='contact' and r['metric']=='rmse' and r['source']=='observed'}
 order='4 12 5 13 6 14'.split()
 fig,axs=plt.subplots(4,3,figsize=(11,9),sharex=True,sharey='row',layout='constrained')
 x=np.arange(6);figdata=[]
 for n,m in enumerate(models):
  axs[0,n].set_title(m,color=ink[n]);series=lambda t:np.array([float(data[m,k,t]['value']) for k in order])
  for l,a in enumerate(axs[:,n]):
   a.grid(axis='y',alpha=.2);a.set_axisbelow(True);a.set_xticks(x,order)
   for j in [1.5,3.5]:a.axvline(j,lw=.6,c='#BBC5CE')
   if l==0:
    for j,t in enumerate(['default_term','shift_term','cross_term']):
     v=series(t);a.bar(x+.23*(j-1),np.arcsinh(v),width=.22,color=['#496B93','#D87A39','#178878'][j],label=['Default','Shifted','Cross'][j])
    a.axhline(0,c='gray',lw=.6);a.set_yticks(np.arcsinh([-300,-10,-1,0,1,10,300]),['−300','−10','−1','0','1','10','300'])
   elif l==1:
    for j,t in enumerate(['observed_heldout','observed_rank','predicted_heldout']):
     a.scatter(x+.18*(j-1),series(t),marker=sym[j],color=ink[j],label=['Obs. residual','Obs. rank','Pred. residual'][j])
   else:
    t=['block_delta','agent_delta'][l-2]
    for j,mode in enumerate(['transfer','scaled','within']):
     vals=np.array([probe.get((m,k,t,mode),np.nan) for k in order])
     a.scatter(x+.18*(j-1),vals,color=ink[j],marker=sym[j],label=['Transfer','Scale corrected','Within color'][j])
     for k,v in zip(order,vals):figdata.append(dict(model=m,color=k,target=t,mode=mode,rmse=v))
    a.set_yscale('log')
   if n==0:a.set_ylabel(['Tracking terms (asinh)','Residual or rank ρ','Block RMSE (px, log)','Agent RMSE (px, log)'][l])
   if n==2 and l<3:a.legend(loc='center left',bbox_to_anchor=(1,.5),fontsize=8,frameon=False)
   if l==3:a.set_xlabel('Color ID')
 fig.suptitle('Error terms, response geometry and contact readouts    /    Matched hue pairs',fontweight='bold')
 finish(fig,out,'fig2_mechanism')
if __name__=='__main__':plots()
