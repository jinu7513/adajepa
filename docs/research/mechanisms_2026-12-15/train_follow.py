"""Isolated native trainer, with instrumentation inserted on the native loss graph."""
from local15 import *
sys.path[:]=[str(L)]+[s for s in sys.path if s not in list(map(str,[J,T,A,O,L]))]
import diagnostics as dg,skip,laws,torch
m=sys.argv.pop(1);reference=m.endswith('-ref')
dest=V/'fits'/m
assert [s for s in sys.argv if s.startswith('hydra.run.dir=')]==['hydra.run.dir='+str(dest)]
laws.install(m);skip.install(m.endswith('-SG'))
src=(L/'train.py').read_text()
def insert(key,code):
 global src
 assert src.split('    def val(')[0].count(key)==1,key
 src=src.replace(key,code+'\n'+key,1)
insert('            z_out, visual_out, visual_reconstructed, loss, loss_components = self.model(','''            net=self.accelerator.unwrap_model(self.model)
            net._capture_source=self.optimizer_steps in dg.marks
            record=None''')
insert('            self.accelerator.backward(loss)', '''            if net._capture_source:
                record=dg.before(net,z_out,dict(pred=loss_components['z_loss'],inv=.1*inverse_loss,sig=.01*gaussian_loss),self.optimizer_steps,self.encoder_optimizer,obs,act)
                if reference and self.optimizer_steps==300:
                    save(dest/'diag/000300.json',record[0])
                    self.save_ckpt(partial_batch=i)
                    raise SystemExit(0)''')
insert('            loss = self.accelerator.gather_for_metrics(loss).mean()', '''            if record is not None:
                rr=dg.after(net,record)
                save(dest/'diag'/('%06d.json'%rr['step']),rr)
                del net._probe_source,record
                if reference and self.optimizer_steps in [1,11,26,51,101]:
                    self.save_ckpt(partial_batch=i+1)''')
os.chdir(L)
# Hydra resolves conf/ relative to the original source file.
f=str(L/'train.py');sys.argv[0]=f;__file__=f
exec(compile(src,f,'exec'),globals())
