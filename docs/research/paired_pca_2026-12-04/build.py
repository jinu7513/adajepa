"""Plot matched PushT default/red states in one TRAIN-only PCA per model."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent
SRC=R.parent/'color_wasserstein_2026-12-02/manifest.json'
MODELS=['D7','S7','C7']
COLORS=['#246bb0','#d43d36']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    sources=json.loads(SRC.read_text())['sources'];records=[];models={};reference=None
    for m in MODELS:
        src=Path(sources[m]['path']);assert sha(src)==sources[m]['sha256']
        with np.load(src) as a:
            pairs=a['val_default_pairs'];assert len(pairs)==128 and len(np.unique(pairs[:,0]))==21
            if reference is None:reference=pairs.copy()
            assert np.array_equal(reference,pairs)
            assert np.array_equal(pairs,a['val_redBlock_pairs'])
            assert np.array_equal(a['val_default_state'],a['val_redBlock_state'])
            train=np.concatenate([a[f'train_{c}_z'] for c in ['default','blue','green']]).astype(float)
            mean=train.mean(0);_,s,v=np.linalg.svd(train-mean,full_matrices=False)
            # Deterministic display sign; no red-dependent orientation or alignment.
            for j in range(3):
                if v[j,np.argmax(np.abs(v[j]))]<0:v[j]*=-1
            radius=np.sqrt(np.var(a['train_default_z'].astype(float),axis=0).sum())
            scores={c:(a[f'val_{c}_z'].astype(float)-mean)@v[:3].T/radius for c in ['default','redBlock']}
            fraction=float(np.sum(s[:3]**2)/np.sum(s**2));fullshift=np.linalg.norm(a['val_default_z']-a['val_redBlock_z'],axis=1)/radius
            models[m]=dict(scores=scores,fraction=fraction,radius=float(radius),source=sources[m],paired_rms_3d=float(np.sqrt(np.mean(np.sum((scores['default']-scores['redBlock'])**2,axis=1)))),paired_rms_full=float(np.sqrt(np.mean(fullshift**2))))
            for i,(ep,frame) in enumerate(pairs):
                for color in scores:
                    records.append(dict(model=m,pair_id=i,episode=int(ep),frame=int(frame),color=color,pc1=scores[color][i,0],pc2=scores[color][i,1],pc3=scores[color][i,2]))
    with (R/'projected_points.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    (R/'manifest.json').write_text(json.dumps(dict(environment='PushT',epoch=5,models={m:{k:v for k,v in d.items() if k!='scores'} for m,d in models.items()},fit='768 TRAIN states: 256 each default/blue/green; one centered PCA per model; no red fit, no whitening, deterministic TRAIN-only sign',normalization='All three axes divided by full-dimensional TRAIN/default centered RMS radius; no per-color centering or alignment',evaluation='128 matched validation windows / 21 trajectories; exact physical-state and window pairing verified across colors and models',links='All 128 pairs; gray segments link identical physical windows. Numbers identify eight uniformly spaced pair IDs, chosen without red inspection.',limitations='PC axes are independent across models. Low-dimensional overlap or separation does not establish full-space invariance, physical readout or planning quality.',script_sha256=sha(__file__)),indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'savefig.dpi':170})
    def panel(ax,m,paired,azim=-55):
        d=models[m];a,b=d['scores']['default'],d['scores']['redBlock']
        if paired:
            for x,y in zip(a,b):ax.plot(*np.stack([x,y]).T,color='#777777',alpha=.30,lw=.65,zorder=1)
        ax.scatter(*a.T,c=COLORS[0],s=13,alpha=.8,depthshade=False,label='Default')
        ax.scatter(*b.T,c=COLORS[1],s=17,marker='^',alpha=.8,depthshade=False,label='Red')
        if paired:
            for i in np.linspace(0,127,8,dtype=int):
                for x,c in [(a[i],COLORS[0]),(b[i],COLORS[1])]:ax.text(*x,str(i),color=c,fontsize=8)
        both=np.concatenate([a,b]);mid=(both.min(0)+both.max(0))/2;half=np.max(np.ptp(both,axis=0))*.57
        ax.set_xlim(mid[0]-half,mid[0]+half);ax.set_ylim(mid[1]-half,mid[1]+half);ax.set_zlim(mid[2]-half,mid[2]+half);ax.set_box_aspect((1,1,1))
        ax.set_xlabel('PC1 / TRAIN radius',labelpad=8);ax.set_ylabel('PC2 / TRAIN radius',labelpad=8);ax.set_zlabel('PC3 / TRAIN radius',labelpad=8)
        ax.view_init(elev=22,azim=azim);ax.tick_params(labelsize=8)
        ax.set_title(f"{m} | top3 variance {100*d['fraction']:.1f}%\n"+('Matched default–red pairs' if paired else 'Default and red state distributions'),pad=10)
    fig=plt.figure(figsize=(17,10))
    for j,m in enumerate(MODELS):
        panel(fig.add_subplot(2,3,j+1,projection='3d'),m,False)
        panel(fig.add_subplot(2,3,j+4,projection='3d'),m,True)
    fig.suptitle('PushT epoch5: D7 / S7 / C7 in TRAIN-only PCA coordinates\nSame physical states in default (blue circles) and red (red triangles); gray lines preserve identity',fontsize=15,y=.985)
    fig.subplots_adjust(left=.025,right=.96,bottom=.035,top=.88,wspace=.12,hspace=.20)
    for ext in ['png','pdf']:fig.savefig(R/f'paired_pca_overview.{ext}',bbox_inches='tight',pad_inches=.5)
    plt.close(fig)
    for m in MODELS:
        fig=plt.figure(figsize=(12,5.5))
        for j,azim in enumerate([-55,35]):panel(fig.add_subplot(1,2,j+1,projection='3d'),m,True,azim)
        fig.suptitle(f'{m}: identical default/red pairs, two camera angles (same PCA)',fontsize=14)
        fig.subplots_adjust(top=.78,left=.015,right=.95,wspace=.12)
        for ext in ['png','pdf']:fig.savefig(R/f'{m}_paired_pca.{ext}',bbox_inches='tight',pad_inches=.5)
        plt.close(fig)
    print(json.dumps({m:{k:v for k,v in d.items() if k not in ['scores','source']} for m,d in models.items()},indent=2))
if __name__=='__main__':main()
