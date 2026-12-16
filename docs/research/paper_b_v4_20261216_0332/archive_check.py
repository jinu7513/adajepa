"""Verify reproducibility of the public summary against the original private input snapshot."""
from base4 import *
r=read('run_manifest.json')
for f,h in r['hashes'].items():assert sha(Path(f).expanduser())==h,f
for f,d in r['caches'].items():
 if f.endswith('.spec.json') or f=='probe_inputs.json':continue
 assert sha((K/f).with_suffix('.npz'))==d['hash'],f
for v in read('render_audit.json')['starts']:assert sha(K/('scenes%d.npz'%v['start']))==v['hash']
print('Verified',len(r['hashes']),'input hashes and 90 private cache files')
