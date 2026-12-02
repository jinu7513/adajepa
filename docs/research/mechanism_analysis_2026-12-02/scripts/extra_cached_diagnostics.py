import json
from pathlib import Path
import numpy as np
from p1 import ROOT,OUT,save,csvwrite
from p2 import partition

def main():
 old=ROOT.parent/'training_geometry_20261202';summary=json.loads((old/'summary.json').read_text());rows=[]
 for key,r in summary['records'].items():
  a=np.load(old/key/'features.npz');colors=['default','blue','green'];x=np.stack([a['val_'+c+'_z'] for c in ['default','redBlock']]).astype(float);record=dict(checkpoint=key,split='validation',colors='default_red',**partition(x));record['shuffle_red_to_correct']=r['colors']['redBlock']['groups']['all']['strategies']['shuffle1']['mse']/r['colors']['redBlock']['groups']['all']['strategies']['predictor']['mse'];rows.append(record)
 csvwrite(ROOT/'P5_color_and_action.csv',rows)
 counts=[]
 for h in [1,3]:
  seen=[]
  for path in sorted((OUT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank').glob('start_*.npz')):
   b=np.load(path);meta=json.loads(path.with_suffix('.json').read_text());seen.append(meta['episode']);motion=np.linalg.norm(b['end'][:,2:4]-b['start'][:,2:4],axis=1);angle=abs((b['end'][:,4]-b['start'][:,4]+np.pi)%(2*np.pi)-np.pi);touch=b['contact'].any(1)
   counts.append(dict(horizon=h,start=path.stem,episode=meta['episode'],phase='contact' if meta['previous_contact'] else 'near' if meta['actual_start_gap']<20 else 'free',start_gap=meta['actual_start_gap'],contact_candidates=int(touch.sum()),moving_block_candidates=int((motion>=2).sum()),rotating_candidates=int((angle>=.02).sum()),contact_and_block_moving=int((touch&(motion>=2)).sum()),no_contact_but_moving=int((~touch&(motion>=2)).sum()),median_block_motion_px=float(np.median(motion)),median_rotation_rad=float(np.median(angle))))
  assert len(seen)==len(set(seen))==15
 csvwrite(ROOT/'P2_contact_bank_counts.csv',counts)
 p1=json.loads((ROOT/'p1_rows.json').read_text());strata=[]
 from summarize_p1 import ci
 for m in ['S0','C0','C5','C6','C7','D7','S7']:
  for h in [1,3]:
   for phase in ['free','near','contact']:
    rr=[r for r in p1['ladder'] if r['model']==m and r['horizon']==h and r['color']=='redBlock' and r['pool']=='all32' and r['method']=='P' and r['start_phase']==phase];strata.append(dict(model=m,horizon=h,color='redBlock',start_phase=phase,**ci([r['regret'] for r in rr])))
 save(ROOT/'P2_start_phase_regret.json',dict(note='Descriptive selection by pre-action contact/gap; small groupedN; no causal contact conclusion.',rows=strata))
 print('Extra cached diagnostics done')
if __name__=='__main__':main()
