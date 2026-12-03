"""Read-only verification of reused deployment reference cells; no evaluation."""
import argparse,json,sys
from pathlib import Path
from paper_b_frozen_mechanism import sha,dump,csvwrite

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--factorial-root',type=Path,required=True);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.source_root));from scripts.report_factorial16 import outcomes
 candidates={};sources={}
 for name in ['planner_adaptive_multiseed_20261201/results.json','same_window_controls/results.json','same_window_ood_20261202/results.json']:
  path=a.factorial_root/name;sources[str(path)]=sha(path)
  for row in json.loads(path.read_text())['cells']:
   if row.get('training_seed',0)!=0 or row.get('planner','cem')!='cem' or not row.get('adaptive',True):continue
   m=row.get('id',row.get('model'));c=row.get('condition',row.get('color'));src=row.get('source',row.get('path'))
   if m in ['D0','D7','S0','S7','C0','C7'] and c in ['default','redBlock','snp1','snp5','L'] and src:candidates[m,c]=(Path(src),row['successes'])
 rows=[]
 for (m,c),(path,count) in sorted(candidates.items()):
  result=outcomes(path);assert result is not None and len(result)==50 and sum(result.values())==count
  marker=json.loads((path/'complete.json').read_text());latest={}
  for line in (path/'per_iter_logs.json').read_text().splitlines():
   x=json.loads(line);latest[int(x['sample_idx'])]=x
  assert all(x['success'] or x['step']==20 for x in latest.values())
  for file in ['complete.json','per_iter_logs.json']:sources[str(path/file)]=sha(path/file)
  rows.append(dict(model=m,condition=c,successes=count,episodes=50,success_rate=count/50,source=str(path),marker_sha256=sources[str(path/'complete.json')],checkpoint_sha256=marker.get('checkpoint_sha256','not in legacy marker'),target_sha256=marker.get('target_sha256','not in legacy marker'),scope='reused CEM adaptive ON; full native; training seed0'))
 assert len(rows)==27
 csvwrite(a.output_root/'deployment_references.csv',rows);dump(a.output_root/'deployment_reference_manifest.json',dict(script_sha256=sha(__file__),sources=sources,note='Original gates retained; markers and 50 sequential terminal task outcomes checked. No new rollout. S0 OOD remains unavailable.'))
 print('Verified',len(rows),'reference cells')
if __name__=='__main__':main()
