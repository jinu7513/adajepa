"""Produce final paired statistics and report only after both queues finish."""
import json,time,zipfile,shutil
from pathlib import Path
import numpy as np
from scripts.factorial16 import OUT
from scripts.adaptation_gain import save
from scripts.robustness_suite.deploy import DEST as DEP,report as deployment_report
from scripts.robustness_suite.analyse import DEST as ANA,ORDER
ROOT=OUT/'robustness_suite_20261201'

def main():
 for folder in [DEP,ANA]:
  while True:
   p=folder/'status.json';s=json.loads(p.read_text()) if p.exists() else {}
   if s.get('state')=='complete':break
   if s.get('state')=='failed':raise RuntimeError(f'{folder}: {s}')
   save(ROOT/'handoff_status.json',dict(state='pending',waiting_for=str(folder),upstream=s));time.sleep(30)
 rows=json.loads((OUT/'manifest.json').read_text());assert deployment_report(rows)==48
 results=json.loads((DEP/'results.json').read_text());data={(c['id'],c['condition']):np.array([c['outcomes'][str(i)] for i in range(50)],float) for c in results['cells']}
 ix=np.random.default_rng(20261201).integers(0,50,(20000,50));contrasts=[]
 for condition in ['snp1','snp5','L']:
  for a,b in [('C7','C5'),('C7','C6'),('C7','D7'),('C7','C0'),('D7','D0')]:
   x=data[a,condition]-data[b,condition];bs=x[ix].mean(1)*100;contrasts.append(dict(condition=condition,contrast=a+' minus '+b,pp=float(x.mean()*100),ci95=np.quantile(bs,[.025,.975]).tolist()))
  interactions={}
  for prefix in ['C','D']:
   x=data[prefix+'7',condition]-data[prefix+'5',condition]-data[prefix+'6',condition]+data[prefix+'4',condition];interactions[prefix]=x;bs=x[ix].mean(1)*100
   contrasts.append(dict(condition=condition,contrast=prefix+' residual*inverse (SIGReg on)',pp=float(x.mean()*100),ci95=np.quantile(bs,[.025,.975]).tolist()))
  x=interactions['C']-interactions['D'];bs=x[ix].mean(1)*100;contrasts.append(dict(condition=condition,contrast='C minus D residual*inverse',pp=float(x.mean()*100),ci95=np.quantile(bs,[.025,.975]).tolist()))
 save(ROOT/'paired_statistics.json',dict(seed=20261201,resamples=20000,results=contrasts,warning='One training seed; exploratory paired-task intervals, unadjusted multiple contrasts. L is a separate physical task.'))
 dest=ROOT/'gpt_handoff';dest.mkdir(exist_ok=True)
 shutil.copy2(ANA/'plotly.min.js',dest/'plotly.min.js')
 text='# All16 SNP and L robustness handoff\n\n'+(DEP/'report.md').read_text()+'\n\n'+(ANA/'report.md').read_text()+'\n\n## Interpretation\n\nAll deployment cells are CEM adaptive ON. Frozen representation analysis has no online updates and uses separate diagnostic replays, not the closed-loop deployment observations. L changes actual physics; SNP changes image pixels on otherwise matched T trajectories. PCA fits clean default T train only; perturbations never fit the axes or readouts. A noisy transition rank can grow because of nuisance, not useful physics. Gate-failed models are included with variance/energy and numerical rank limitations. One seed does not establish generality. No new training or extra adaptive-OFF/GD runs are included.\n'
 (dest/'report.md').write_text(text);(dest/'report.txt').write_text(text)
 for p in [ROOT/'paired_statistics.json',DEP/'results.json',ANA/'protocol.json']:shutil.copy2(p,dest/(p.parent.name+'_'+p.name))
 for name in ORDER:
  d=dest/name;d.mkdir(exist_ok=True)
  for file in ['results.json','extended_metrics.json','pca_conditions.png','pca_conditions.pdf','pca_conditions_3d.html','topk_probes.png','spectra.png']:shutil.copy2(ANA/name/file,d/file)
 with zipfile.ZipFile(ROOT/'gpt_handoff.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in dest.rglob('*'):
   if f.is_file():z.write(f,str(Path('gpt_handoff')/f.relative_to(dest)))
 save(ROOT/'handoff_status.json',dict(state='complete',report=str(dest/'report.md'),archive=str(ROOT/'gpt_handoff.zip')))
if __name__=='__main__':
 try:main()
 except Exception as e:save(ROOT/'handoff_status.json',dict(state='failed',error=repr(e)));raise
