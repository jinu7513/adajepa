"""Create private recovery archives without credentials, caches, or rendered maze images.

Run before decommissioning and again after active jobs finish. Captures atomic
checkpoint files, but live logs are a time-spanning snapshot, not a paused job.
"""
import argparse,hashlib,json,os,tarfile,time
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def build(output,items,exclude):
    if output.exists():raise FileExistsError(output)
    temporary=output.with_suffix('.tar.partial');manifest=[]
    def keep(info):
        parts=Path(info.name).parts
        if any(p in exclude for p in parts) or info.name.endswith(('.tmp','.tmp.npy')):return None
        if info.issym():return None
        if info.isfile():manifest.append(dict(path=info.name,bytes=info.size,mtime=info.mtime))
        return info
    with tarfile.open(temporary,'w') as archive:
        for source,name in items:
            archive.add(source,arcname=name,recursive=True,filter=keep)
    temporary.replace(output)
    # Store hashes outside the archive so extraction can be checked first.
    digest=sha(output)
    output.with_suffix('.sha256').write_text(f'{digest}  {output.name}\n')
    output.with_suffix('.files.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dict(path=str(output),bytes=output.stat().st_size,sha256=digest,files=len(manifest))

def main():
    p=argparse.ArgumentParser()
    for name in ['experiment-root','source-root','maze-root','initialization-root','targets','medium-source','output-dir']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--training-data',type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    status=a.output_dir/'backup_status.json'
    def save(x):
        t=status.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(status)
    save(dict(state='creating_core',started_unix=time.time()))
    items=[(a.experiment_root,'artifacts/factorial16'),(a.source_root,'source/pusht'),
           (a.maze_root,'source/medium'),(a.initialization_root,'initialization'),
           (a.targets,'datasets/pushobj_eval'),(a.medium_source,'datasets/point_maze_medium_states')]
    exclusions={'.git','.env','.ssh','.netrc','wandb','__pycache__','.pytest_cache',
                'two_track_outputs','temporal_straightening','eval_outputs'}
    # experiment_root is explicitly reintroduced under artifacts, not excluded.
    core=build(a.output_dir/'research_recovery_core.tar',items,exclusions)
    save(dict(state='creating_training_data' if a.training_data else 'complete',core=core))
    data=build(a.output_dir/'pusht_training_data.tar',[(a.training_data,'datasets/pusht_noise')],exclusions) if a.training_data else None
    save(dict(state='complete',core=core,training_data=data,finished_unix=time.time(),
              note='Private local backup only. Download or copy off this server before shutdown. Refresh after active experiments finish. Maze render bank is reproducible and intentionally excluded.'))
if __name__=='__main__':main()
