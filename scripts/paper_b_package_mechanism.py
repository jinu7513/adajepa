"""Normalize new publication CSV line endings and hash reports/code; no recomputation."""
import argparse,json
from pathlib import Path
from paper_b_frozen_mechanism import sha

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report-root',type=Path,required=True);p.add_argument('--pooled-root',type=Path,required=True);a=p.parse_args();repo=Path(__file__).resolve().parents[1]
 for root in [a.report_root,a.pooled_root]:
  assert (root/'PROTOCOL.md').is_file() and (root/'REPORT.md').is_file()
  for f in root.glob('*.csv'):f.write_bytes(f.read_bytes().replace(b'\r\n',b'\n'))
 code=sorted((repo/'scripts').glob('paper_b_*.py'))+sorted((repo/'tests').glob('test_paper_b_*.py'))
 (a.report_root/'published_code_hashes.json').write_text(json.dumps({str(p.relative_to(repo)):sha(p) for p in code},indent=2)+'\n')
 for root in [a.report_root,a.pooled_root]:
  files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
  (root/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(root))+'\n' for p in files))
if __name__=='__main__':main()
