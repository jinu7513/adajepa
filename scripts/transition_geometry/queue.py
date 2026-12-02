"""Finite CPU analysis queue; never schedules training or modifies existing workers."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from scripts.adaptation_gain import save
from scripts.factorial16 import sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();d=a.dest
    assert json.loads((d/'smoke/status.json').read_text())['state']=='complete'
    assert json.loads((d/'smoke_h3/status.json').read_text())['state']=='complete'
    for h in [1,3]:
        out=d/f'full_h{h}'
        steps=[['scripts.transition_geometry.counterfactual','--dest',str(out),'--states','15','--actions','32','--horizon',str(h)],['scripts.transition_geometry.effect_analysis','--dest',str(out)]]
        for args in steps:
            save(d/'queue_status.json',dict(state='running',module=args[0],horizon=h,updated_unix=time.time()))
            with (d/f'full_h{h}.log').open('a') as f:rc=subprocess.call([sys.executable,'-m',*args],stdout=f,stderr=subprocess.STDOUT)
            if rc:
                save(d/'queue_status.json',dict(state='failed',module=args[0],horizon=h,exit_code=rc));return
    save(d/'queue_status.json',dict(state='complete',scope='15 independent starts x32 actions x5models x2colors, H1/H3',updated_unix=time.time()))
    state=json.loads((d/'run_status.json').read_text());state.update(P2='complete bounded H1/H3 cohort; longer horizon and extra models pending',P3='complete H1/H3 candidate ranking; horizon25 MPC and adapted ranking pending');save(d/'run_status.json',state)
    with (d/'report.md').open('a') as f:f.write('\n## Bounded counterfactual cohort completed\n\nSee full_h1 and full_h3 for live-rendered deterministic banks, raw features, error decompositions, action-effect spectra, pusher-matched pair counts and physical regret. All5 primary models use identical banks. 15 independent source trajectories,32 proposals per start; bootstrap shares source-cluster resamples. H3 recorded-action candidate reaches the recorded goal by construction: oracle-success is not evidence of general planning ability. Primary latent fidelity uses no legacy readout; physical decoded accuracy inherits the legacy readout fitting caveat. All results remain single training seed.\n')
if __name__=='__main__':main()
