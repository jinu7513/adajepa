from common15 import *
from collections import Counter
from datetime import datetime
import re,zipfile
UUID='GPU-9ab701a1-91b6-1a8d-5a27-b17d2ec5962e'
def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')
def snapshot():
 with zipfile.ZipFile(Z/'analysis.tmp','w',compression=zipfile.ZIP_DEFLATED) as z:
  for f in sorted(N.rglob('*')):
   if f.is_file() and f.suffix in ('.md','.py','.json','.png','.txt','.yaml','.sh','.csv') and 'logs' not in f.parts:z.write(f,f.relative_to(N))
  for f in [A/'PROTOCOL.md',O/'PROTOCOL.md',R/'frozen_gain_2026-12-14/METHODS.md']:z.write(f,'protocols/'+f.parent.name+'.md')
 (Z/'analysis.tmp').replace(Z/'analysis.zip')
def latest(p):
 if not p.exists():return ''
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-8192));return f.read().decode(errors='replace')
def progress(j):
 if j['kind']=='train':
  f=folder(j['model'])/'sampling_progress.jsonl'
  if f.exists():
   for l in reversed(latest(f).splitlines()):
    try:
     d=json.loads(l);return f"epoch {d['epoch']}/5, batch {d['batch']}/61929"
    except:pass
 t=latest(Path(j.get('log','/nonexistent')))
 hits=re.findall(r'(?:sample_idx|Sample|sample|Episode|episode|Task)[ :=#]+\d+|\d+/50|\d+/61929|\d+/10\b',t)
 return hits[-1] if hits else '첫 기록 대기'
def morning(man):
 p=read(J/'progress.json');c=Counter(j['state'] for j in man['jobs'])
 q=[j for j in man['jobs'] if j['state'] in ['queued','running']]
 eta=sum(j['hours'] for j in q);running=[j for j in q if j['state']=='running']
 if running:eta-=min(running[0]['hours'],(time.time()-running[0]['started'])/3600)
 wait=(40-p['complete'])*p['average_seconds']/7200
 lines=['# Push-T 야간 실험',stamp(),f"상태 {man['state']} · PID {man['pid']} · 물리 GPU 0 전용 {UUID}",
 f"기존 seed 100 배포 {p['complete']}/40 · GPU 1/2 기존 큐 유지",
 ' · '.join(f'{l} {c[k]}' for k,l in zip(['complete','running','queued','blocked','failed','reused'],['완료','실행','대기','차단','실패','재사용'])),
 f'기존 배포 잔여 약 {wait:.1f}시간. 신규 큐 약 {max(0,eta):.1f}시간. S7/C7 실측 22.76/23.60시간 기준. 추가 seed 도착 및 실패에 따라 변동.',
 '오늘 아침까지는 S0 SNP1과 S6 일부 학습 예상. 단일 모델도 약 23시간 소요.',
 '실행 중 '+str([(r['key'],progress(r)) for r in running]),'다음 '+str([r['key'] for r in q if r['state']=='queued'][:5]),
 '검증된 신규 결과와 실패 기록']
 for j in man['jobs']:
  if j['state'] in ['complete','failed','blocked']:lines.append(f"- {j['key']} {j['state']} {str(j.get('result',''))[:250]}")
 lines.append('CPU 추가 캐시 '+str(len(list(Z.glob('*_?.npz'))))+'개 · 분석 경고 '+str(man.get('analysis_errors',[])))
 if man.get('note'):lines.append(man['note'])
 if (N/'missing.json').exists():lines.append('아직 미집계한 진단 '+str(read(N/'missing.json')))
 lines+=['','## 해석','1. seed 0에서 Red 0→7 상호작용은 S−D +60%p, C−D +44%p. Red에서 Default를 빼면 +4, +44%p. C−D 6→7은 +54%p이고 D의 하락이 6%p 기여한다.',
 '2. H1 S7은 색상 차이를 추적하고 C7은 작은 차이와 유의미한 행동 에너지를 함께 보인다. S0의 Red 상태 분산은 TRAIN 대비 0.03% 미만으로 비율 해석에 주의한다.',
 '3. 단일 평가 seed와 제한된 시작점에서 인과성, 최적 p, 일반화나 두 방식의 동등성은 확정할 수 없다.']
 put(N/'MORNING.md','\n\n'.join(lines)+'\n')
if __name__=='__main__':print((N/'MORNING.md').read_text())
