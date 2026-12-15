from status15 import *
import tempfile
import re
import ast
for p in N.glob('*.py'):ast.parse(p.read_text())
for path in re.findall(r'\]\(([^)]+)\)',(N/'README.md').read_text()):assert (N/path).exists(),path
checks=[]
for m in ['C4','C5','C6','C7','D7']:
 cache=(W/'action_offset_cache14' if m.endswith('7') else Z)/f'{m}_0.npz'
 if not cache.exists():continue
 with np.load(cache) as f:
  for j,c in itertools.product(range(15),range(2)):
   name=['default','redBlock'][c]
   path=B/f'transition_geometry_followup/20261201_v2/full_h1/raw/{m}_start_{j:03}_{name}.npz'
   with np.load(path) as z:
    for b,k in enumerate(['observed','predicted'],1):
     err=float(abs(z[k]-f[f'1_{j}_{c}'][b,:,:384]).max())
     checks.append(dict(model=m,start=j,color=name,field=k,max_abs=err))
     assert err<.002,(m,j,c,err)
write('cache_validation.csv',checks)
print(len(checks),'legacy candidate checks, max error',max(r['max_abs'] for r in checks))
subprocess.run([sys.executable,'test15.py'],check=True)
snapshot()
with tempfile.TemporaryDirectory(dir=Z) as temp,zipfile.ZipFile(Z/'analysis.zip') as z:
 assert z.testzip() is None and 'README.md' in z.namelist() and 'METHODS.md' in z.namelist()
 assert not any(Path(f).suffix in ['.pt','.pth','.pkl','.npz','.log'] for f in z.namelist())
 z.extractall(temp)
 subprocess.run([sys.executable,'offline.py'],cwd=temp,check=True)
 print(len(z.namelist()),'files in standalone verified export',sha(Z/'analysis.zip'))
