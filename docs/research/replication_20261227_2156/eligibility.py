from common27 import *
def check_old():
 root=O/'eligibility';root.mkdir(exist_ok=True)
 p=root/'execution_protocol.json'
 if not p.exists():shutil.copyfile(B/p.name,p)
 assert sha(p)==sha(B/p.name)
 for m in ['S7-SG','C7-SG','S4','S5','S6','P50','Cycle','P23']:
  d=path(m);a=root/m;a.mkdir(exist_ok=True)
  for k in ['checkpoints','hydra.yaml']:
   f=a/k
   if not f.exists():f.symlink_to(d/k)
   assert f.resolve()==(d/k).resolve()
  if not (a/'selection.json').exists():
   subprocess.run([sys.executable,'-m','scripts.select_factorial16',str(a),'--device','cpu'],check=True,cwd=L)
  assert read(a/'selection.json')['checkpoint_metrics']['5']['sha256']==sha(d/'checkpoints/model_5.pth')
if __name__=='__main__':check_old()
