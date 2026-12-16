"""Publish only validated Paper B result files. Run as a user timer."""
import csv,fcntl,hashlib,json,math,os,re,subprocess,sys
from pathlib import Path

home=Path.home()
root=home/'adajepa-paper-b'
research=root/'docs/research'
y=research/'mechanisms_2026-12-15'
n=research/'overnight_2026-12-15'
v=home/'adajepa-visual-robustness/mechanisms15'
t=home/'adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/joint_training_seeds_20261214'
branch='research/paper-b-predictor-compatible'
ref='refs/heads/'+branch
url='https://github.com/jinu7513/adajepa.git'
os.chdir(root)
lock=(v/'publisher.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def git(*a):
 return subprocess.check_output(['git',*a],text=True,timeout=100).strip()
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def atomic(p,s):
 q=p.with_suffix('.publishing');q.write_text(s);q.replace(p)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def remote():return git('ls-remote',url,ref).split()[0]
def check():
 assert git('symbolic-ref','HEAD')==ref and git('remote','get-url','--push','origin')==url
 assert not git('diff','--cached','--name-only')
 return git('rev-parse','HEAD')
pending=v/'publish_pending.json'
def push(commit,base):
 assert check()==commit
 if remote()!=commit:
  assert remote()==base
  git('push',url,commit+':'+ref)
 assert remote()==commit
 pending.unlink(missing_ok=True)
 print('Verified on GitHub',commit)
base=check()
if pending.exists():
 req=read(pending)
 if base==req['base']:pending.unlink()
 else:
  assert git('rev-parse',base+'^')==req['base'] and git('show','-s','--format=%s',base)==req['title']
  assert sorted(git('diff','--name-only',req['base'],base).splitlines())==req['files']
  push(base,req['base'])
paths={}
def include(p):
 assert p.resolve()==p and p.is_file() and p.stat().st_size<8_000_000
 b=p.read_bytes()
 if p.suffix=='.png':assert b.startswith(b'\x89PNG')
 else:
  s=b.decode()
  assert not re.search(r'(?i)github_pat_|gh[pousr]_[a-z0-9]{20}|BEGIN .*PRIVATE KEY|(?:password|api[_-]?key|access[_-]?token)\s*[:=]|https?://[^/\s]+@',s)
  if p.suffix=='.csv':
   with p.open() as f:
    r=csv.reader(f);width=len(next(r))
    assert width and all(len(row)==width for row in r)
 paths[str(p.relative_to(root))]=hashlib.sha256(b).hexdigest()
def changed():
 tracked=set(git('ls-files','--',*paths).splitlines())
 return sorted((set(paths)-tracked)|set(git('diff','--name-only','HEAD','--',*paths).splitlines()))
a=read(n/'manifest.json');q=read(v/'review.json')
report=['# Paper B · 검증된 결과','새 결과가 확인될 때 갱신합니다. 시간과 배치 진행률만 바뀐 경우는 생략합니다.','[5단계 분석](README.md) · [배포 결과](../overnight_2026-12-15/cells.csv) · [OFF 비교](off_contrasts.csv) · [페어링 실험](../overnight_2026-12-15/sweep.csv)','## 추가 학습 완료 기록','아래 오차는 검증 데이터에서 계산했습니다. Red 배포 성공률은 별도 표에 기록합니다.','|모델|학습 seed|epoch|정규화 오차|gate|체크포인트 SHA-256 앞 12자리|\n|---|---|---|---|---|---|']
cache=v/'verified_training.json';seen=read(cache) if cache.exists() else {}
for p in sorted(t.glob('seed[12]/[DCS][0-7]/complete.json')):
 r=read(p);m=p.parent.name;i=int(p.parent.parent.name[-1])
 if r['state']!='complete':continue
 assert (r['model'],r['training_seed'],r['epochs'])==(m,i,5)
 sel=read(p.parent/'selection.json');z=sel['checkpoint_metrics']['5'];ck=p.parent/'checkpoints/model_5.pth'
 assert z['optimizer_steps']==309645 and z['sha256']==r['checkpoints']['5']['sha256']
 key=str(ck);sig=[ck.stat().st_size,ck.stat().st_mtime_ns,z['sha256']]
 if seen.get(key)!=sig:
  assert digest(ck)==z['sha256'];seen[key]=sig
 assert math.isfinite(z['normalized_error'])
 report[-1]+=f"\n|{m}|{i}|5|{z['normalized_error']:.5f}|{sel['selected_epoch']}|{z['sha256'][:12]}|"
atomic(cache,json.dumps(seen))
report+=['## 야간 실험 및 추가 검증',' · '.join(j['key'] for j in a['jobs'] if j['state']=='complete') or '대기 중']
report+=['## 추가 배포 성공률 · 평가 seed 100','|모델|학습 seed|조건|성공 수|성공률|\n|---|---|---|---|---|']
cells={(r['model'],r['seed'],r['color']):r for r in rows(n/'cells.csv')}
for j in a['jobs']:
 if j['state']!='complete' or j['kind'] in ('train','diagnose'):continue
 key=(j['model'],str(j['seed']),j['kind'])
 if key not in cells:continue
 pct=float(cells[key]['percent'])
 assert 0<=pct<=100 and abs(pct-2*round(pct/2))<1e-6
 report[-1]+=f"\n|{key[0]}|{key[1]}|{key[2]}|{round(pct/2)}/50|{pct:.0f}%|"
diag=[]
for m in ['C7-SG','S7-SG','C7-ref','S7-ref','P23','Cycle']:
 for p in sorted((v/'fits'/m/'diag').glob('??????.json')):
  r=read(p)
  assert int(p.stem)==r['step'] and math.isclose(r['app']+r['state'],r['total'],rel_tol=3e-5)
  if 'actual' not in r:assert m.endswith('-ref') and r['step']==300
  else:assert math.isclose(r['app']+r['actual'],r['after_app'],abs_tol=1e-6)
  assert all(isinstance(x,(int,float)) and math.isfinite(x) for k,x in r.items() if k not in ['batch','rng'])
  diag.append(dict(model=m,**r))
if diag:
 import io
 buf=io.StringIO();writer=csv.DictWriter(buf,sorted(set().union(*(r.keys() for r in diag))),lineterminator='\n')
 writer.writeheader();writer.writerows(diag)
 atomic(y/'training_diagnostics.csv',buf.getvalue());include(y/'training_diagnostics.csv')
 report.append('[학습 도중 기록된 진단값](training_diagnostics.csv) · 최종 학습 완료 여부는 작업표 참조')
for j in q['jobs']:
 if j['state']!='verified' or not j['attempts']:continue
 m=j['model'];k=j['kind'];assert re.fullmatch('C7-SG|S7-SG|[CS]7-ref|Cycle|P23|[DSC]7',m)
 report.append(f"{m} · seed {int(j['seed'])} · {k} · {j['id'][:12]}")
 if k=='fit' and not m.endswith('-ref'):include(y/f'pairs_{m}.csv')
 if k=='offline':
  assert len(rows(y/f'endpoint_{m}.csv'))==2 and len(rows(y/f'clusters_{m}.csv'))==30
  for name in ['endpoint_{}','clusters_{}','geometry_{}_3','geometry_{}_5']:include(y/(name.format(m)+'.csv'))
if (y/'repeat6.csv').exists() and (y/'repeat6_starts.csv').exists():
 rr=rows(y/'repeat6.csv');raw=rows(y/'repeat6_starts.csv')
 if len(raw)==15*len(rr):
  report+=['## D6와 C6의 seed 1 오프라인 결과','|모델|평가|Red Q|Red 응답 NSE|색상 차이 추적 NSE|\n|---|---|---|---|---|']
  for r in rr:
   m=r['model'];bank=r['bank'];assert m in ('D6','C6') and bank in ('temporal','H1') and r['seed']=='1'
   g=[x for x in raw if x['model']==m and x['bank']==bank]
   assert sorted(int(x['cluster']) for x in g)==list(range(15))
   for metric,num,den in [('RQ','Rprediction','Rtransition'),('RNSE','Rloss','Renergy'),('NSE','error','actual')]:
    assert math.isclose(float(r[metric]),sum(float(x[num]) for x in g)/sum(float(x[den]) for x in g),rel_tol=1e-6)
   report[-1]+=f"\n|{m}|{bank}|{float(r['RQ']):.3f}|{float(r['RNSE']):.3f}|{float(r['NSE']):.3f}|"
  include(y/'repeat6.csv');include(y/'repeat6_starts.csv')
for r in rows(y/'off.csv'):
 assert len(r['off_bits'])==50 and sum(map(int,r['off_bits']))==int(r['off'])
for s in ['off.csv','off_contrasts.csv']:include(y/s)
for s in 'cells outcomes deployment interactions joint_paired seed0 mechanism clusters mechanism_means latent_interactions sweep pair_counts'.split():
 include(n/(s+'.csv'))
for s in ['sweep.png','interactions.png']:include(n/s)
latest=y/'LATEST.md';body='\n\n'.join(report)+'\n'
if not latest.exists() or latest.read_text()!=body:atomic(latest,body)
include(latest)
if not changed():
 print('No new results');sys.exit()
subprocess.run([sys.executable,str(n/'offline.py')],cwd=n,check=True,timeout=120)
for p in [n/'MORNING.md',y/'MORNING.md',y/'jobs.csv']:include(p)
files=changed()
assert check()==base==remote()
for p in files:assert digest(Path(p))==paths[p]
title='Refresh verified Paper B results '+hashlib.sha256(json.dumps(paths,sort_keys=True).encode()).hexdigest()[:12]
atomic(pending,json.dumps(dict(base=base,title=title,files=files)))
new=[s for s in files if not git('ls-files','--',s)]
if new:git('add','-N','-f','--',*new)
git('-c','user.name=Codex','-c','user.email=codex@openai.com','commit','--only','-m',title,'--',*files)
commit=check()
assert git('rev-parse',commit+'^')==base and sorted(git('diff','--name-only',base,commit).splitlines())==files
push(commit,base)
