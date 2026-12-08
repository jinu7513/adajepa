"""Check precision sensitivity and independent historical gate diagnostics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import json,numpy as np,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent;b=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16');rows=[];m=json.loads((p/'manifest.json').read_text())
for n in ['D1','C1','C5']:
 src=b/n/'selection.json';s=json.loads(src.read_text());m['files'][str(src)]=hashlib.sha256(src.read_bytes()).hexdigest()
 x=np.load(b/'robustness_suite_20261201/analysis'/n/'features.npz')['default_z'];ranks={}
 for dtype in [np.float32,np.float64]:
  z=x.astype(dtype);c=z-z.mean(0);w=np.linalg.svd(c,compute_uv=False).astype(float)**2;w=w[w>0]/w.sum();ranks[np.dtype(dtype).name]=float(np.exp(-np.sum(w*np.log(w))))
 rows.append(dict(model=n,old_selection=s['checkpoint_metrics']['5'],old_selected_epoch=s['selected_epoch'],same270window_rank_by_centering_precision=ranks))
(p/'precision_and_gate_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
for name in ['analyze.py','report.py','precision_audit.py','PROTOCOL.md','precision_and_gate_audit.json']:m['files'][str(p/name)]=hashlib.sha256((p/name).read_bytes()).hexdigest()
(p/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
