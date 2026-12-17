"""Native admission, trainer and job locks, with deterministic lane preferences."""
from paths17 import *
def module17(path=D17):
 p=path/'worker.py';src=p.read_text()
 before="candidates=sorted(jobs,key=lambda j:(j['family']!=prefer,j['priority'],j['id']))"
 assert src.count(before)==1
 src=src.replace(before,"candidates=rank17(jobs,gpu)")
 # Keep original non-overwrite policy on any interrupted training. Inherit reservation until runner exits.
 src=src.replace('stderr=subprocess.STDOUT)','stderr=subprocess.STDOUT,pass_fds=(own.fileno(),admission.fileno(),gl.fileno(),lock.fileno()))')
 g=dict(__file__=str(p),__name__='native17',rank17=rank17)
 exec(compile(src,str(p),'exec'),g)
 return g
if __name__=='__main__':
 gpu=int(sys.argv[1]); assert gpu in (1,2)
 os.chdir(D17)
 assert load(manifest)==load(A17/'joint.json')
 module17()['worker'](gpu,'medium')
