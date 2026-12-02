from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
r=list(csv.DictReader((ROOT/'P2_topk_physical.csv').open()));models=['S0','C0','C5','C6','C7','D7','S7'];ks=['1','2','4','8','16','32','64','full'];fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for m in models:
 rows=[next(x for x in r if (x['model'],x['color'],x['target'],x['k'])==(m,'redBlock','block_xy',k)) for k in ks]
 axs[0].plot(range(8),[float(x['train_variance_explained']) for x in rows],'o-',label=m)
 axs[1].plot(range(8),[float(x['euclidean_rmse']) for x in rows],'o-',label=m)
axs[0].set_ylabel('Train/default state variance explained');axs[1].set_ylabel('Held-out red block XY Euclidean RMSE (px)');axs[1].set_yscale('log');axs[1].axhline(81.769,ls='--',c='gray',label='Train constant')
for ax in axs:ax.set_xticks(range(8),ks);ax.set_xlabel('State principal components (full=384D)');ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.suptitle('Variance concentration does not guarantee transferable physical content\nTrain-only PCA and grouped CV; red used only for evaluation')
fig.savefig(ROOT/'figures/P2_variance_vs_content.png',dpi=190);fig.savefig(ROOT/'figures/P2_variance_vs_content.pdf')
