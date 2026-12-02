"""Matched-cohort contact plots and trajectory-cluster uncertainty."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.diagnose_c7_contact import DEST
from scripts.adaptation_gain import save


def main():
    records=json.loads((DEST/'records.json').read_text())
    one=[r for r in records if r['horizon']==1]
    rng=np.random.default_rng(20261130);stats=[]
    for color in ('default','redBlock'):
        for phase in ('free','onset','sustained','release'):
            rows=[r for r in one if r['color']==color and r['phase']==phase]
            eps=sorted({r['episode'] for r in rows})
            totals=np.array([[sum(r['latent_off_mse'] for r in rows if r['episode']==e),
                              sum(r['latent_on_mse'] for r in rows if r['episode']==e)] for e in eps])
            draws=totals[rng.integers(len(eps),size=(2000,len(eps)))].sum(1)
            gain=100*(draws[:,0]-draws[:,1])/draws[:,0]
            stats.append(dict(color=color,phase=phase,episodes=len(eps),gain_pct_ci95=np.quantile(gain,[.025,.975]).tolist()))
    save(DEST/'adaptation_bootstrap.json',dict(method='2000 trajectory-cluster bootstrap draws; episode sampling uncertainty only, not training-seed uncertainty',rows=stats))
    index={(r['color'],r['episode'],r['transition']):r for r in one}
    offsets=range(-1,4);matched=[];event_ids=[]
    for r in one:
        if r['color']!='default' or r['phase']!='onset':continue
        ep,t=r['episode'],r['transition']
        if all((c,ep,t+k) in index for c in ('default','redBlock') for k in offsets):event_ids.append((ep,t))
    for color in ('default','redBlock'):
        for k in offsets:
            rows=[index[color,ep,t+k] for ep,t in event_ids]
            if not rows:continue
            point=dict(color=color,offset=k,events=len(rows),episodes=len({r['episode'] for r in rows}))
            for key in ('latent_off_mse','latent_on_mse','readout_position_mse_px','actual_translation_px','reconstruction_foreground_mse'):
                point[key]=float(np.mean([r[key] for r in rows]))
            matched.append(point)
    save(DEST/'matched_contact_events.json',dict(event_ids=event_ids,points=matched,
                                             protocol='All contact onsets/recontacts with complete offsets -1..3, fixed cohort at every offset; correlated events from same trajectory, no causal adjustment for motion. Readout uses start-of-chunk frame.'))
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for color,c in [('default','tab:blue'),('redBlock','tab:red')]:
        points=[p for p in matched if p['color']==color];x=[p['offset'] for p in points]
        axes[0].plot(x,[p['latent_off_mse'] for p in points],'-o',color=c,label=f'{color} OFF')
        axes[0].plot(x,[p['latent_on_mse'] for p in points],'--o',color=c,label=f'{color} ON')
        axes[1].plot(x,[math.sqrt(p['readout_position_mse_px']) for p in points],'-o',color=c,label=color)
        axes[2].plot(x,[p['actual_translation_px'] for p in points],'-o',color=c,label=color)
    for ax in axes:
        ax.axvline(0,color='gray',ls=':');ax.set_xlabel('Chunks relative to contact onset (5 controls each)');ax.legend(fontsize=8)
    axes[0].set_ylabel('Next-step latent MSE');axes[1].set_ylabel('Start-frame position readout RMSE (px)');axes[2].set_ylabel('Actual block translation per chunk (px)')
    fig.suptitle(f'C7 matched contact events: {len(event_ids)} events / {len(set(e for e,t in event_ids))} trajectories; same cohort at every offset')
    fig.tight_layout();fig.savefig(DEST/'matched_contact_event_curves.png',dpi=160);plt.close(fig)
    print(f'Matched events: {len(event_ids)} from {len(set(e for e,t in event_ids))} trajectories')


if __name__=='__main__':main()
