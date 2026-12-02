"""Prepared launch commands; explicit epoch budget, completed-data gate, S reservation."""
import argparse,fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('DATASET_DIR',ROOT/'data'))/'point_maze_medium'
OLD=Path(os.environ.get('ADAJEPA_OUTPUT_ROOT',ROOT/'two_track_outputs/seed0_a5500/factorial16'))
def command(name,epochs):
    checkpoints=sorted(set([e for e in [5,10,15,20] if e<=epochs]+[epochs]))
    return ['bash',str(ROOT/'maze_python.sh'),'train.py','--config-name','train','env=medium_color',
        'encoder=scratch_resnet_gem','predictor=vit','+experiment/factorial16=base',
        'training.seed=0',f'training.epochs={epochs}',f'training.checkpoint_epochs=[{",".join(map(str,checkpoints))}]',
        'training.initial_checkpoint=null',f'training.color_pair_mode={"cross_window_random" if name.startswith("C") else "default_only"}',
        f'training.factorial_inverse_weight={.1 if name.endswith("7") else 0}',
        f'training.factorial_sigreg_weight={.01 if name.endswith("7") else 0}',
        f'model.forward_mode={"residual" if name.endswith("7") else "direct"}',
        '+wandb_project=adajepa_medium_factorial',f'+wandb_run_name=medium-{name}-seed0',
        f'hydra.run.dir={ROOT/"outputs"/f"epochs{epochs}"/name}']
def main():
    p=argparse.ArgumentParser();p.add_argument('--id',choices=['D0','D7','C0','C7'],required=True)
    p.add_argument('--epochs',type=int,required=True);p.add_argument('--gpu',type=int,choices=[0,2],required=True)
    a=p.parse_args();assert a.epochs>0
    if not (ROOT/'preparation/READY.json').exists():raise RuntimeError('Complete data+smoke verification required; read preparation/status.json')
    with (OLD/f'.worker-gpu{a.gpu}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in ['S0','S7']:
            s=OLD/'same_window_controls'/name/'status.json'
            if json.loads(s.read_text()).get('state')!='complete':raise RuntimeError('Existing S work must finish first')
        used=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        if used>1000:raise RuntimeError('GPU is not idle')
        subprocess.run(command(a.id,a.epochs),cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu)),check=True)
if __name__=='__main__':main()
