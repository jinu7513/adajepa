from local15 import *
import runpy,torch
from planning.adajepa import AdaJEPATrainer
from planning.adajepa_mpc import AdaJEPAMPCPlanner
before=AdaJEPAMPCPlanner.plan
def frozen(self,*args,**kwargs):
    trainer=self.adajepa_trainer
    assert trainer.steps==0
    def digest():
        h=hashlib.sha256()
        for t in trainer.wm.predictor.state_dict().values():h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    h=digest()
    result=before(self,*args,**kwargs)
    assert digest()==h
    save(Path(os.environ['PB_OUT'])/'immutable.json',dict(same=True,updates=0,predictor=h,checkpoint=os.environ['PB_CP']))
    return result
def forbidden(*a,**k):raise AssertionError('unexpected optimizer step')
for cls in (torch.optim.Adam,torch.optim.AdamW,torch.optim.SGD):cls.step=forbidden
AdaJEPAMPCPlanner.plan=frozen
os.chdir(L);runpy.run_path(str(L/'plan.py'),run_name='__main__')
