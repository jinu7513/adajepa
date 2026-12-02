"""Validate completed render bank and publish READY only after all checks."""
import json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
from scripts.prepare_medium import DEST,save
ROOT=Path(__file__).resolve().parents[1]
def main():
    while True:
        states=[json.loads((DEST/f'render_worker_{i}.json').read_text()) for i in range(2)]
        if all(s.get('state')=='complete' and not s.get('smoke') for s in states):break
        for i,s in enumerate(states):
            if s.get('state')!='complete' and subprocess.run(['tmux','has-session','-t',f'medium_render{i}'],capture_output=True).returncode:
                latest=json.loads((DEST/f'render_worker_{i}.json').read_text())
                if latest.get('state')!='complete':raise RuntimeError(f'Render worker{i} stopped before completion; inspect render{i}.log')
        save(ROOT/'preparation/status.json',dict(state='rendering',workers=states,training_started=False));time.sleep(30)
    assert (ROOT/'preparation/smoke_checks.json').exists()
    smoke=json.loads((ROOT/'preparation/smoke_checks.json').read_text());assert smoke['passed']
    meta=json.loads((DEST/'manifest.json').read_text());train=set(meta['train_episodes']);val=set(meta['val_episodes'])
    assert len(train)==3600 and len(val)==400 and not train&val and train|val==set(range(4000))
    count=0;size=0
    for ep in range(4000):
        for c in ['default','blue','green']+(['redBlock'] if ep in val else []):
            p=DEST/'colors'/c/f'episode_{ep:04d}.npy';a=np.load(p,mmap_mode='r')
            assert a.shape==(100,224,224,3) and a.dtype==np.uint8
            count+=1;size+=p.stat().st_size
    assert count==12400
    result=dict(state='ready',arrays=count,frames=1240000,bytes=size,train_trajectories=3600,val_trajectories=400,
        training_started=False,epoch_budget='Explicit --epochs required;20 remains proposed',smoke=smoke)
    save(ROOT/'preparation/READY.json',result);save(ROOT/'preparation/status.json',result)
if __name__=='__main__':
    try:main()
    except Exception as e:save(ROOT/'preparation/status.json',dict(state='failed',error=repr(e)));raise
