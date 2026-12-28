import sys
from pathlib import Path
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'replication_20261227_2156'))
from common27 import *
import protocol as p,yaml,pickle,collections
ev=p.ev
palette={0:'#994326',4:'#267C99',8:'#E66439',12:'#39BAE6'}
models=['D7','S7','C7']
matrix=[(m,i,k) for i in range(3) for m in models[1:] for k in palette]+[('D7',i,k) for i in range(3) for k in palette]
pilots={15:R/'brightness_four_20261228_0645',195:R/'brightness_20261228_0642'}
def hue(k):return 195 if k%8 else 15
def name(m,i,k):return f'{m}_{i}_H{hue(k):03}V{60 if k<8 else 90}'
def root(*a):return O/'jobs'/name(*a)
def cmd(m,i,k):
 c=ev.base.command(str(path(m,i)),'redBlock',100,root(m,i,k))
 c[c.index('env_kwargs_override={color: Red}')]='env_kwargs_override={color: "'+palette[k]+'"}'
 return c
def cfg(m,i,k):
 return dict(p.reference,ckpt_base_path=str(path(m,i)),env_kwargs_override=None if k=='default' else {'color':palette.get(k,'Red')})
def load(f):return yaml.safe_load(Path(f).read_text())
refs={(r['model'],int(r['seed']),r['color']):r for r in rows(N/'cells.csv') if r['model'] in models and r['color'] in p.colors}
phys='167ff67a3e5b993e3fb689464ed50e644ed15676c38c8b85607824279d17b0ee'
manifest=home/'manifest.json'
queue=O/'queue.json'
def git(d,*args):return subprocess.check_output(['git',*args],cwd=d,text=True).strip()
def freeze():
 import importlib.metadata as md
 assert not manifest.exists()
 q=read(queue)
 files=[L/'plan.py',*sorted((L/'planning').glob('*.py')),*sorted((L/'env/pusht').glob('*.py')),Path(ev.base.__file__),Path(ev.__file__),Path(p.__file__),M/'worker.py',M/'queue27.py',Path(ev.base.TARGETS)]
 pins={str(f):sha(f) for f in files}
 a=[]
 for j,(m,i,k) in enumerate(matrix):
  id0=name(m,i,k);h=refs[m,i,'redBlock']['checkpoint']
  assert sum(t['id']==id0 for t in q)==int(j<8) and not root(m,i,k).exists()
  a.append(dict(model=m,seed=i,color=k,rgb=palette[k],id=id0,priority=0 if j<8 else 1 if j<24 else 2,checkpoint=h,red_config=refs[m,i,'redBlock']['config'],config=cfg(m,i,k),command=cmd(m,i,k),key=ident([h,i,k,palette[k],phys,ev.tasks,pins,cfg(m,i,k),100])))
 assert len(set(x['key'] for x in a))==36
 save(manifest,dict(time=stamp(),plan=sha(home/'PLAN.md'),matrix_hash=ident(a),matrix=a,known='see PLAN.md, 8 queued, none started',queue=sha(queue),pins=pins,physical=phys,tasks=ident(ev.tasks),rng='eval 100, task 100*j+1, bootstrap 1215',git={str(d):[git(d,'rev-parse','HEAD'),git(d,'branch','--show-current'),git(d,'status','--short','-uno')] for d in [home,L]},versions={n:md.version(n) for n in ['gym','pygame','pymunk','torch','numpy']}))
 save(home/'freeze.json',dict(manifest=sha(manifest),time=stamp()))
def frozen():
 r=read(manifest)
 assert sha(manifest)==read(home/'freeze.json')['manifest'] and r['plan']==sha(home/'PLAN.md') and r['matrix_hash']==ident(r['matrix']) and ident(ev.tasks)==r['tasks']
 for f,h in r['pins'].items():assert sha(f)==h,f
 return r
if __name__=='__main__':freeze()
