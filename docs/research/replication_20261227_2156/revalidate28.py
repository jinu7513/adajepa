"""Revalidate all cells using the existing gate, with two CPU cache paths versioned separately."""
import inspect,shutil
from gate27 import *
import gate27 as gate
root=O/'ref28'
def check():
 lockplan()
 for suffix in ('preflight.json','residuals.csv'):
  old=root/('block2_'+suffix);arch=M/('attempt1_'+suffix)
  if not arch.exists():shutil.copyfile(old,arch)
  assert sha(old)==sha(arch)
 before=read(M/'attempt1_preflight.json')
 assert set(before['failures'])=={'C4_0','C5_0'} and not before['passed']
 for p,h in before['pins'].items():assert sha(p)==h,p
 new=[]
 for m in ['C4','C5']:
  for j in range(15):
   p=root/f'panel_{m}_0_{j}.npz';q=p.with_suffix('.json');tag=read(q)
   assert tag['device']=='cpu' and tag['batch']==32 and tag['hash']==sha(p) and tag['code']==sha(M/'replay28.py')
   new+= [p,q]
 # Only change the cache location and its expected producer. Keep gate.run and
 # its tolerances, aggregations, exclusions and dry-run checks intact.
 src=inspect.getsource(gate.one)
 def replace(a,b):
  nonlocal src
  assert src.count(a)==1
  src=src.replace(a,b)
 replace("target=old if reuse else O/old.name","cpu_cell=(m,i) in [('C4',0),('C5',0)];target=old if reuse else (root if cpu_cell else O)/old.name;assert target.is_file()")
 replace("tag['code']==sha(__file__)","tag['code']==sha(M/'replay28.py' if cpu_cell else __file__)")
 ns=dict(vars(gate),root=root)
 exec(src,ns)
 def checked(m,i,pins,report):
  for f in [M/'replay28.py',M/'revalidate28.py',M/'attempt1_preflight.json',M/'attempt1_residuals.csv',*new]:
   if str(f) not in pins:pins[str(f)]=sha(f)
  return ns['one'](m,i,pins,report)
 gate.one=checked
 assert gate.run(required,True)
 gate.verify()
 g=read(gatefile)
 assert len(rows(M/'block2_residuals.csv'))>=600 and g['passed']
 print(g['observed'],g['max_abs'],g['JS_Red'],g['JS_panel'])
if __name__=='__main__':check()
