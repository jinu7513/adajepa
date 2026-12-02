"""Read-only path and recovery preflight. Never starts training or changes artifacts."""
import argparse,json,os,importlib.util
from pathlib import Path

def main():
    from scripts.factorial16 import ROOT,DATA,SOURCE,TARGETS,OUT
    checks={k:dict(path=str(v),exists=v.exists()) for k,v in dict(repository=ROOT,pusht_data=DATA,
        initial_checkpoint=SOURCE,targets=TARGETS,artifacts=OUT).items()}
    for module in ['torch','hydra','numpy','pygame','pymunk','mujoco_py']:
        checks[module]=dict(import_spec_found=importlib.util.find_spec(module) is not None)
    metadata=[]
    for p in [OUT/'manifest.json',OUT/'execution_protocol.json',ROOT/'preparation/READY.json']:
        if p.exists():
            try:
                obj=json.loads(p.read_text());metadata.append(dict(path=str(p),json_valid=True,old_host_paths='/home/jinwoo/' in json.dumps(obj)))
            except Exception as exc:metadata.append(dict(path=str(p),json_valid=False,error=str(exc)))
    print(json.dumps(dict(checks=checks,metadata=metadata,note='Read-only. Dependency discovery is not an import/render test. Restore/rebase metadata and run smoke tests before launch.'),indent=2))
if __name__=='__main__':main()
