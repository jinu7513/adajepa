import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from p1 import ROOT,OUT,sha256,save
from summarize_p1 import ci

def main():
 sources={'C7':OUT/'C7/eval/redBlock','S7':OUT/'same_window_controls/S7/deployment/cem/redBlock'};summ={};success={};hashes=[]
 for m,p in sources.items():
  meta=json.loads((p/'complete.json').read_text());hashes.append(meta['target_sha256']);last={}
  for line in (p/'per_iter_logs.json').read_text().splitlines():
   if not line.strip():continue
   r=json.loads(line);last[r['sample_idx']]=r
  assert set(last)==set(range(50));su=np.array([bool(last[i]['success']) for i in range(50)]);logs=[json.loads(s) for s in (p/'logs.json').read_text().splitlines() if s.strip()];final=[r['final_eval/success_rate'] for r in logs if 'final_eval/success_rate' in r][-1];assert np.isclose(su.mean(),final);success[m]=su
  summ[m]=dict(successes=int(su.sum()),tasks=50,rate=final,metadata=meta,files={str(p/f):sha256(p/f) for f in ['complete.json','per_iter_logs.json','logs.json']})
 assert len(set(hashes))==1
 diff=success['C7'].astype(float)-success['S7'].astype(float)
 save(ROOT/'latest_deployment_evidence.json',dict(verified_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),models=summ,C7_minus_S7=ci(diff),discordant={'C7_only':int((success['C7']&~success['S7']).sum()),'S7_only':int((success['S7']&~success['C7']).sum())},limits='Paired evaluation tasks, one training seed; frozen diagnostics do NOT reproduce online adaptation/search or prove mechanism of deployment difference.'))
 print(summ['S7']['successes'],ci(diff))
if __name__=='__main__':main()
