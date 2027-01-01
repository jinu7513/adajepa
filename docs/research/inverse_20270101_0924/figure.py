from base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
fig,axes=plt.subplots(1,3,figsize=(14.4,6.7))
fig.subplots_adjust(left=.142,right=.98,top=.77,bottom=.165,wspace=.25)
ink='#172c40';slate='#43576b'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':slate})
data={(r['metric'],r['contrast'],r['seed']):r for r in rows(I/'contrasts.csv') if r['regime']=='C' and r['color']=='Red'}
fig.text(.015,.925,'Inverse dynamics under the Red shift',size=21,weight='bold')
fig.text(.015,.868,'Cross-window training   /   ON minus OFF within each predictor type   /   Interaction = residual effect − direct effect',size=12,color=slate)
for j,(name,title,unit,sgn) in enumerate([('actions_delta_observed_all_R2','Action decoding','Change in observed action R²',1),('displacement_delta_predicted_contact_RMSE','Block prediction','Reduction in contact RMSE (world units)',-1),('success_pp','Closed-loop control','Change in success (percentage points)',1)]):
 ax=axes[j];ax.set_title(title,loc='left',size=15,weight='bold',pad=14,color=ink)
 ax.axvline(0,color='#7d909f',lw=1.3);ax.set_axisbelow(True)
 for a,t in enumerate(['delta0','delta1','J']):
  y=2-a
  if a==2:ax.axhspan(-.45,.45,fc='#f3f5f7',zorder=-3)
  for i,s in enumerate(['0','1','2','rep']):
   r=data[name,t,s];x=sgn*float(r['value']);lo,hi=sorted(sgn*float(r[k]) for k in ['lo','hi'])
   off=[.29,.1,-.08,-.29][i];c=['#b85a26','#4888b6','#427b79','#0f344d'][i]
   label=['Discovery 0','Seed 1','Seed 2','Mean of 1 and 2'][i]
   ax.plot([lo,hi],[y+off]*2,color=c,lw=2.1 if i==3 else 1,alpha=.94 if i==3 else .66)
   ax.plot(x,y+off,marker=['s','o','^','D'][i],ms=6.2,color=c,label=label if j==a==0 else None)
 ax.set_ylim(-.5,2.5);ax.grid(axis='x',color='#e6edf2')
 ax.set_yticks([0,1,2],['Interaction','Residual','Direct'] if not j else [],weight='bold',size=12)
 ax.xaxis.set_major_locator(MaxNLocator(nbins=5));ax.tick_params(length=0,pad=7,colors=slate)
 ax.set_xlabel(unit,labelpad=10,size=10.5)
 for sp in ax.spines.values():sp.set_visible(False)
fig.legend(loc='lower left',bbox_to_anchor=(.012,.011),ncol=4,frameon=False,fontsize=10)
fig.text(.524,.044,'95% paired cluster intervals conditional on the fitted models and probes.',size=10,color=slate)
fig.savefig(I/'inverse_effects.png',dpi=155,bbox_inches='tight')
fig.savefig(I/'inverse_effects.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
