from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]/'docs/research/paper_b_predictor_compatible';d=pd.read_csv(R/'frozen_predictor_final.csv');d['encoder']=d.fit.str.split('_').str[0];d['predictor']=d.fit.str.split('_').str[1];d['seed']=d.fit.str.split('_').str[2];s=d.groupby(['encoder','predictor','color'])[['visual_over_copy','block_xy_rmse_px']].agg(['mean','std']);s.to_csv(R/'frozen_predictor_summary.csv');fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained');labels=['C6 direct','C6 residual','C7 direct','C7 residual']
for row,c in enumerate(['default','redBlock']):
 for col,(metric,title) in enumerate([('visual_over_copy','Visual prediction / copy'),('block_xy_rmse_px','Decoded block XY RMSE (px)')]):
  keys=[(e,p,c) for e in ['C6','C7'] for p in ['direct','residual']];v=[s.loc[k,(metric,'mean')] for k in keys];err=[s.loc[k,(metric,'std')] for k in keys];a=ax[row,col];a.bar(range(4),v,yerr=err,capsize=4,color=['#94a3b8','#475569','#93c5fd','#2563eb']);a.set_xticks(range(4),labels,rotation=15);a.set_title(c+': '+title);a.grid(axis='y',alpha=.2)
fig.suptitle('Frozen C6/C7 encoders; fresh predictors, 10,000 updates\nMean ± SD of 3 predictor initializations (one encoder seed); TRAIN/default readout, 1,024 test windows / 21 trajectories')
for ext in ['png','pdf']:fig.savefig(R/f'frozen_predictor_final.{ext}',dpi=160)
