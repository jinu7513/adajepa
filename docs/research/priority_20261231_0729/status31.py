from design import *
h=read(here/'checks.json');q=rows(here/'queue.csv')
t=['# Execution ledger','',f"Validated four-color cells {h['four36']}/36. Gradient checkpoints {h['gradients']}/{h['available_gradient_cases']} available. Trajectory measurements {h['trajectory']}. Final probe fits {h['health_models']}/18.",'','## Active at snapshot','']
for r in q:
 if r['status']=='active':t.append(f"- GPU {r['gpu']} · {r['id']}")
t+=['','See [worker ledger](queue.csv) and [validation](deployment_validation.json). The original bank failure is historical and was superseded by the [strict preflight](../replication_20261227_2156/block2_preflight.json). Pilot failures listed in repair_audit.csv are preflight refusals. Their original failed markers remain until recovery acquires each cell. Actual planner failures require review.','','## Matched success by seed (%)','','|Model|Seed|Default|Red|Dark orange|Dark cyan|Bright orange|Bright cyan|I (pp), 95% CI|','|---|---|---|---|---|---|---|---|---|']
a=rows(here/'deployment_join.csv');b=rows(here/'deployment_contrasts.csv')
def contrast(m,i):
 r=next((r for r in b if (r['model'],r['group'],r['term'])==(m,i,'I')),None)
 return 'pending' if not r else '%.1f [%.1f, %.1f]'%tuple(float(r[k]) for k in ('estimate','lo','hi'))
for m in ['S7','C7','D7']:
 for i in '012':
  y={r['color']:r['percent'] for r in a if (r['model'],r['seed'])==(m,i)}
  t.append('|'+ '|'.join([m,i]+[y[k] or '—' for k in ['Default','Red','0','4','8','12']]+[contrast(m,i)])+'|')
 t.append('|'+m+'|1–2|—|—|—|—|—|—|'+contrast(m,'replication')+'|')
t+=['','Primary brightness comparison uses training seeds 1–2. A blank indicates missing validation. The pilot has a separate row.','','## Delayed SG at epoch 5','']
for m in ['S7-late','C7-late']:
 f=next((r for r in rows(here/'trajectory.csv') if r['model']==m and r['step']=='309645'),None)
 v={r['color']:r['percent']+'%' for r in rows(here/'control_minus_on.csv') if r['model']==m}
 t.append(f"- {m} · F {float(f['F']) if f else 'pending'} · Default {v.get('default','pending')} · Red {v.get('redBlock','pending')}")
put(here/'STATUS.md','\n'.join(t)+'\n')
