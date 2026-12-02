"""Small local dashboard for the authorized queue; no scheduling or model mutation."""
import json,time,re
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
Q=Path(__file__).resolve().parent
P=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/frozen_predictor_2x2_20261202')
def read(p):
 try:return json.loads(Path(p).read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}
def save(p,x):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def update():
 jobs=[]
 for p in Q.glob('*_jobs.json'):jobs+=read(p)
 rows=[]
 for job in jobs:
  s=read(Q/'jobs'/job['id']/'status.json');r=dict(id=job['id'],family=job['family'],state=s.get('state','queued'),gpu=s.get('gpu'),updated=s.get('updated'),progress='')
  if job.get('kind')=='deployment':
   st=read(job['completion']);r['progress']=f"S7 OFF default/red, 50 tasks each; {st.get('state','queued')} {st.get('color','')}"
  elif job['family']=='medium' and s.get('state')=='running':
   p=Q/'jobs'/job['id']/'run.log'
   if p.exists():
    with p.open('rb') as f:f.seek(max(0,p.stat().st_size-65536));text=f.read().decode(errors='replace')
    matches=re.findall(r'Epoch (\d+) (Train|Val):.*?\|\s*(\d+)/(\d+)',text)
    if matches:
     ep,phase,n,total=matches[-1];r['progress']=f'epoch {ep}/20 {phase} {n}/{total}'
     if phase=='Train':r['rough_hours_per_20epochs']=round((time.time()-s['started'])/max(1,(int(ep)-1)*int(total)+int(n))*int(total)*20/3600,2)
  elif job['id']=='separation_cache':
   st=read(P/'cache_status.json');r['progress']=' '.join(str(st.get(k,'')) for k in ['encoder','split','color','windows','total'])
  elif job['family']=='separation':
   folder=Path(job['completion']).parent;st=read(folder/'status.json');r['progress']=f"updates {st.get('step',0)}/{st.get('total_steps',100 if 'pilot' in job['id'] else 10000)}"
  rows.append(r)
 fits=[]
 for p in (P/'fits').glob('*/metrics.json') if (P/'fits').exists() else []:
  name=p.parent.name
  for x in read(p):
   if x['color'] in ['default','redBlock']:fits.append({'fit':name,**x})
 now=datetime.now(ZoneInfo('America/New_York')).isoformat();save(Q/'dashboard.json',dict(updated=now,jobs=rows,predictor_metrics=fits))
 lines=['# Authorized long-training queue',f'Updated: {now}','','Medium: D/S/C0,7; seed0;20epochs each. Frozen2x2: C6/C7 encoders × Direct/Residual, common frozen action/proprio,3 predictor initialization seeds,10,000updates per fit. These seeds do not replicate encoder training.','', '|Job|State|GPU|Progress|','|---|---|---:|---|']
 lines+=['|'+ '|'.join(str(r[k]) for k in ['id','state','gpu','progress'])+'|' for r in rows]
 lines+=['','## Latest frozen-predictor measurements','','|Fit|Update|Color|Prediction/copy|Shuffled/copy|Block XY RMSE px|','|---|---:|---|---:|---:|---:|']
 for fit in sorted(set(r['fit'] for r in fits)):
  step=max(r['step'] for r in fits if r['fit']==fit)
  for r in fits:
   if r['fit']==fit and r['step']==step:lines.append(f"|{fit}|{step}|{r['color']}|{r['visual_over_copy']:.4f}|{r['shuffled_visual_over_copy']:.4f}|{r['block_xy_rmse_px']:.2f}|")
 lines+=['','Fixed new8192/1024-window train/validation cohort; readouts fit only on TRAIN/default. Interim updates are learning curves, not final conclusions. Old candidate-bank or deployment results are not directly comparable to these errors. Existing active evaluations are not preempted. GPU locks are released between queued jobs. Failed jobs remain failed for inspection rather than silently being counted as complete.']
 (Q/'REPORT.md').write_text('\n'.join(lines)+'\n');return rows
if __name__=='__main__':
 while True:
  rows=update()
  if rows and all(r['state'] in ['complete','failed'] for r in rows):break
  time.sleep(30)
