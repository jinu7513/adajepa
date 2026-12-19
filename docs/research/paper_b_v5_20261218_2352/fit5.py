"""Admitted worker entry point. Never takes ownership of a GPU."""
from env5 import *
check()
m=sys.argv[1];i=int(sys.argv.pop(2))
assert m in ('S7-SG','C7-SG') and i in (1,2)
key=f'{m}_{i}'
root5=H/'fits'/key
spec=read(K/f'{m}.spec.json')
assert sha(Y/'train_follow.py')==spec['old'] and sha(F/'instrument.py')==spec['observer']
if '--cfg' not in sys.argv:
 assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
 assert sys.argv[2:]==read(H/'proposals.json')[key]['argv'][4:]
 assert not (root5/'checkpoints/model_5.pth').exists()
sys.path[:0]=[str(F),str(Y)]
import instrument as obs5
obs5.K=H/key
src=(Y/'train_follow.py').read_text().replace("dest=V/'fits'/m","dest=root5")
for hook,when in [('            if net._capture_source:\n                record=dg.before','before'),('            if record is not None:\n                rr=dg.after','after')]:
 assert src.count(hook)==1
 src=src.replace(hook,"            obs5.capture(self,net,m,'"+when+"',loss_components,obs,act)\n"+hook)
src=src.replace('if reference and self.optimizer_steps in [1,11,26,51,101]:','if self.optimizer_steps in [100,300,1000,3000]:').replace('                    self.save_ckpt(partial_batch=i+1)','''                    self.save_ckpt(partial_batch=i+1)
                    shutil.copyfile(dest/'checkpoints/model_latest.pth',dest/('branch_%d.pth'%self.optimizer_steps))''')
exec(compile(src,str(Y/'train_follow.py'),'exec'),globals())
