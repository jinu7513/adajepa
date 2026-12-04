"""TRAIN-only common PCA for matched default/blue/green/red validation states."""
from pathlib import Path
import csv,hashlib,itertools,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
R=Path(__file__).resolve().parent
MODELS=['D7','S7','C7'];TRAIN_COLORS=['default','blue','green'];COLORS=TRAIN_COLORS+['redBlock']
PAIRS=list(itertools.combinations(COLORS,2))
PALETTE={'default':'#505050','blue':'#2475dc','green':'#1eaa61','redBlock':'#df3434'}
MARKERS={'default':'o','blue':'^','green':'s','redBlock':'D'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    source=json.loads((R.parent/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources']
    old=list(csv.DictReader((R.parent/'color_wasserstein_2026-12-02/all_color_pairs.csv').open()))
    models={};metrics=[];points=[];reference=None
    for m in MODELS:
        assert sha(source[m]['path'])==source[m]['sha256']
        with np.load(source[m]['path']) as a:
            ids=a['val_default_pairs'];assert len(ids)==128 and len(np.unique(ids[:,0]))==21
            if reference is None:reference=ids.copy()
            assert np.array_equal(reference,ids)
            for c in COLORS:
                assert np.array_equal(ids,a[f'val_{c}_pairs'])
                assert np.array_equal(a['val_default_state'],a[f'val_{c}_state'])
            train=np.concatenate([a[f'train_{c}_z'] for c in TRAIN_COLORS]).astype(float)
            mean=train.mean(0);_,s,v=np.linalg.svd(train-mean,full_matrices=False)
            for j in range(3):
                if v[j,np.argmax(abs(v[j]))]<0:v[j]*=-1
            radius=np.sqrt(np.var(a['train_default_z'].astype(float),axis=0).sum())
            full={c:(a[f'val_{c}_z'].astype(float)-mean)/radius for c in COLORS}
            xyz={c:full[c]@v[:3].T for c in COLORS}
            models[m]=dict(xyz=xyz,variance=float(np.sum(s[:3]**2)/np.sum(s**2)),radius=float(radius))
            for c in COLORS:
                for i,(ep,frame) in enumerate(ids):
                    points.append(dict(model=m,color=c,pair_id=i,episode=int(ep),frame=int(frame),pc1=xyz[c][i,0],pc2=xyz[c][i,1],pc3=xyz[c][i,2]))
            for ca,cb in PAIRS:
                for k,features in [(3,xyz),(384,full)]:
                    x,y=features[ca],features[cb];dist=cdist(x,y,'sqeuclidean');ii,jj=linear_sum_assignment(dist)
                    w2=float(np.sqrt(np.maximum(0,dist[ii,jj].mean())))
                    prev=next(r for r in old if r['model']==m and r['representation']=='state' and int(r['k'])==k and r['color_a']==ca and r['color_b']==cb)
                    assert np.isclose(w2,float(prev['w2_over_full_default_radius']),rtol=1e-7,atol=1e-9)
                    paired=float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1))))
                    assert w2<=paired+1e-9
                    metrics.append(dict(model=m,color_a=ca,color_b=cb,k=k,train_top3_variance=models[m]['variance'],paired_rms_over_full_train_default_radius=paired,w2_over_full_train_default_radius=w2,centroid_shift_over_full_train_default_radius=float(np.linalg.norm(x.mean(0)-y.mean(0)))))
    write(R/'metrics.csv',metrics);write(R/'projected_points.csv',points)
    (R/'manifest.json').write_text(json.dumps(dict(environment='PushT',epoch=5,joint_training_seed=0,sources={m:source[m] for m in MODELS},pca='One centered PCA/model fitted to256 TRAIN states per default/blue/green; no red, no per-color centering, no whitening; TRAIN-only deterministic signs',normalizer='full384D TRAIN/default centered RMS radius, shared across colors and dimensions within each model',cohort='128 matched validation windows /21 trajectories',validation='Exact physical-state/window equality across models/colors; all36 recomputed W2 values match historical public table; W2 <= paired RMS',training_support={'D7':['default'],'S7':TRAIN_COLORS,'C7':TRAIN_COLORS},script_sha256=sha(__file__)),indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'savefig.dpi':160})
    def panel(ax,m,colors,lines=False):
        xyz=models[m]['xyz'];allx=np.concatenate(list(xyz.values()))
        if lines:
            for x,y in zip(xyz[colors[0]],xyz[colors[1]]):ax.plot(*np.stack([x,y]).T,c='#888888',alpha=.28,lw=.6)
        for c in colors:ax.scatter(*xyz[c].T,c=PALETTE[c],marker=MARKERS[c],s=13,alpha=.8,depthshade=False,label=('red' if c=='redBlock' else c))
        mid=(allx.min(0)+allx.max(0))/2;half=max(np.ptp(allx,axis=0))*.56
        ax.set_xlim(mid[0]-half,mid[0]+half);ax.set_ylim(mid[1]-half,mid[1]+half);ax.set_zlim(mid[2]-half,mid[2]+half)
        ax.set_box_aspect((1,1,1));ax.view_init(elev=22,azim=-55)
        ax.set_xlabel('PC1 / TRAIN radius');ax.set_ylabel('PC2 / TRAIN radius');ax.set_zlabel('PC3 / TRAIN radius');ax.tick_params(labelsize=8)
        ax.set_title(f'{m}: '+(' ↔ '.join(c.replace('redBlock','red') for c in colors) if lines else f"top3 variance {100*models[m]['variance']:.1f}%"),pad=12)
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(R/f'{name}.{ext}',bbox_inches='tight',pad_inches=.45)
        plt.close(fig)
    fig=plt.figure(figsize=(16,5.5))
    for j,m in enumerate(MODELS):
        ax=fig.add_subplot(1,3,j+1,projection='3d');panel(ax,m,COLORS);ax.legend(loc='upper right',fontsize=8)
    fig.suptitle('PushT epoch5: default / blue / green / red in a common TRAIN-only PCA per model\n128 matched validation windows; D7 trained on default only, S7/C7 on default/blue/green; red held out',fontsize=14,y=1.02)
    fig.subplots_adjust(left=.02,right=.94,top=.83,wspace=.18);save(fig,'four_colors_3d')
    fig=plt.figure(figsize=(16,14))
    for i,pair in enumerate([(c,'redBlock') for c in TRAIN_COLORS]):
        for j,m in enumerate(MODELS):panel(fig.add_subplot(3,3,i*3+j+1,projection='3d'),m,pair,True)
    fig.suptitle('Matched physical states across colors: all128 pairs connected\nSame axes and limits within each model; gray=default, blue=blue, green=green, red=red (held out)',fontsize=15,y=.98)
    fig.subplots_adjust(left=.02,right=.94,top=.90,wspace=.18,hspace=.22);save(fig,'red_correspondences_3d')
    fig,axs=plt.subplots(1,2,figsize=(15,4.5))
    for ax,k in zip(axs,[3,384]):
        a=np.array([[next(r['paired_rms_over_full_train_default_radius'] for r in metrics if r['model']==m and r['k']==k and (r['color_a'],r['color_b'])==pair) for pair in PAIRS] for m in MODELS])
        im=ax.imshow(a,vmin=0,vmax=max(r['paired_rms_over_full_train_default_radius'] for r in metrics),cmap='YlOrRd',aspect='auto')
        for i in range(3):
            for j in range(6):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='white' if a[i,j]>1 else 'black')
        ax.set_xticks(range(6),[a.replace('redBlock','red')+'–'+b.replace('redBlock','red') for a,b in PAIRS],rotation=35,ha='right');ax.set_yticks(range(3),MODELS);ax.set_title(f'{k} dimensions: paired-state RMS')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Distance / full TRAIN/default radius',shrink=.8)
    fig.suptitle('Appearance displacement of identical physical states (same normalizer across dimensions)',fontsize=11)
    save(fig,'paired_distance_table')
    for m in MODELS:
        print(m,[(r['color_a']+'-'+r['color_b'],round(r['paired_rms_over_full_train_default_radius'],4)) for r in metrics if r['model']==m and r['k']==384])
if __name__=='__main__':main()
