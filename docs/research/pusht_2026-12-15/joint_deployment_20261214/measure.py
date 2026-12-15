import subprocess,time,statistics,json,sys
from pathlib import Path
def steps(o):
 p=Path(o)/'logs.json'
 return sum('"mpc/success_rate"' in t for t in p.read_text().splitlines()) if p.exists() else 0
def sample(seconds,paths):
 cols='utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu'
 def get():
  return list(map(float,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu='+cols,'--format=csv,noheader,nounits'],text=True).split(',')))
 start=time.monotonic();before=[steps(o) for o in paths];a=[]
 while time.monotonic()-start<seconds:
  a.append(get());time.sleep(.45)
 elapsed=time.monotonic()-start
 result={k:[min(x),round(statistics.mean(x),2),statistics.median(x),max(x)] for k,x in zip(cols.split(','),zip(*a))}
 counts=[steps(o)-b for o,b in zip(paths,before)]
 return dict(seconds=elapsed,n=len(a),stats=result,steps=counts,rate=sum(counts)/elapsed,paths=paths)
if __name__=='__main__':
 v=sample(int(sys.argv[1]),sys.argv[2:] or [json.load(open('current.json'))['output']]);print(json.dumps(v))
