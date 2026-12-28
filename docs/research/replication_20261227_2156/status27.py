from common27 import *
jobs=rows(M/'jobs.csv');meta=read(M/'validation.json')
s=['# Verified delivery ledger','', 'See [all jobs](jobs.csv), [manifest](manifest.csv), [planned handover](handover.csv) and [live commands](README.md). This ledger describes recorded artifacts only.','']
for state in ['done','active','failed','reserved','handover']:
 s+=['### '+state.title(),'']
 for j in jobs:
  if j['status']==state:s.append('- '+j['id']+(' · '+j['result']+'/50' if j['result'] else ''))
 s+=['']
s+=['## Decision gates','',f"Verified complete panels cover {meta['panel_counts']} model-seed cells. Block 2 preflight passed = {meta['bank_passed']}. A missing or false gate holds all four fits.",'','Reused historical adaptive controls, D7/S7/C7 panel cells and PointMaze checkpoints. Existing jobs on the other GPUs retain priority. No SG seed 2 or fresh predictor fits.','', 'SG replication determines whether both F signs persist. Delayed SG requires exact continuation before assessing maintenance. C4/C5 deployment and missing Same cells determine the full factorial. P2 is estimation only and requires separate on-device engineering checks.']
if meta["bank_passed"]:
 s+=["","The failed bank_0_panel job is the archived first attempt. The separate December 28 full revalidation supersedes it for admission. See [reference audit](REFERENCE.md)."]
if (M/"device_toggle.csv").exists():s+=["","The [direct cuDNN test](device_toggle.csv) has written results."]
if (M/'p2_result.json').exists():s+=['',str(read(M/'p2_result.json'))]
put(M/'STATUS.md','\n'.join(s).strip()+'\n')
