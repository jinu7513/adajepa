import os,subprocess,sys,json,time
from pathlib import Path
P=Path('/home/jinwoo/adajepa-point-maze/preparation/original_medium_recipe_20261207')
R=P/'runtime'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(R),WANDB_MODE='offline',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
results={}
for name in ['D0','D7','S7','C7']:
    out=P/'smoke'/name
    if (out/'checkpoints/model_1.pth').exists(): raise RuntimeError('Smoke already exists; preserve it and choose a new directory for retesting')
    out.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-u',str(R/'train.py'),'--config-path',str(P/'configs'),'--config-name',name,
         'training.epochs=1','training.batch_size=2','training.save_every_x_epoch=1',
         'training.checkpoint_epochs=[1]','training.num_reconstruct_samples=1','training.mixed_precision=no',
         'env.num_workers=1','+env.dataset.smoke_windows=2',f'hydra.run.dir={out}']
    with (out/'entrypoint.log').open('w') as f:
        done=subprocess.run(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=240)
    results[name]=done.returncode
    print(name,done.returncode,flush=True)
    if done.returncode: print((out/'entrypoint.log').read_text()[-3500:],flush=True);break
(P/'smoke_results.json').write_text(json.dumps(results,indent=2))
