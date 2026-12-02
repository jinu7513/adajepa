from pathlib import Path
import itertools,json
import numpy as np
import matplotlib.pyplot as plt
from analyze import R,MODELS,KS,COLORS,metrics,write,sha
manifest=json.loads((R/'manifest.json').read_text());rows=[]
for m in MODELS:
 a=dict(np.load(manifest['sources'][m]['path']));train=np.concatenate([a[f'train_{c}_z'] for c in COLORS[:3]]).astype(float);mu=train.mean(0);_,_,v=np.linalg.svd(train-mu,full_matrices=False);u=v.T
 for rep in ['state','observed_transition']:
  def feat(split,c):return a[f'{split}_{c}_z'].astype(float) if rep=='state' else a[f'{split}_{c}_next'].astype(float)-a[f'{split}_{c}_z'].astype(float)
  train_def=feat('train','default')@u;radius=float(np.sqrt(np.var(train_def,axis=0).sum()));scores={c:feat('val',c)@u for c in COLORS}
  for k in KS:
   for ca,cb in itertools.combinations(COLORS,2):
    z=metrics(scores[ca][:,:k],scores[cb][:,:k]);rows.append(dict(model=m,representation=rep,k=k,color_a=ca,color_b=cb,**z,w2_over_full_default_radius=z['w2']/radius))
write(R/'all_color_pairs.csv',rows)
fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained')
for row,k in enumerate([3,384]):
 for col,m in enumerate(['D7','S7','C7']):
  a=np.zeros((4,4))
  for r in rows:
   if r['model']==m and r['k']==k and r['representation']=='state':i,j=COLORS.index(r['color_a']),COLORS.index(r['color_b']);a[i,j]=a[j,i]=r['w2_over_full_default_radius']
  ax=axs[row,col];im=ax.imshow(a,vmin=0,vmax=1.4,cmap='magma');ax.set_xticks(range(4),COLORS,rotation=30,ha='right');ax.set_yticks(range(4),COLORS);ax.set_title(f'{m}, {k} PCs')
  for i in range(4):
   for j in range(4):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='white' if a[i,j]<.65 else 'black')
fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.7,label='W2 / full384 train-default state radius')
fig.suptitle('All color pairs: same128 physical states, own train-only PCA per model\nCommon full-dimensional normalizer across k;3D projection can hide appearance shifts in the tail.')
for ext in ['png','pdf']:fig.savefig(R/'figures'/f'all_color_pairs.{ext}',dpi=180)
plt.close(fig);manifest['all_pairs_script_sha256']=sha(__file__);(R/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('all color pairs complete')
