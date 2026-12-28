from common27 import *
m,i=sys.argv[1:];d=path(m,int(i))
assert (d/'checkpoints/model_5.pth').exists() and not (d/'selection.json').exists()
subprocess.run([sys.executable,'-m','scripts.select_factorial16',str(d)],cwd=L,check=True)
assert read(d/'selection.json')['checkpoint_metrics']['5']['sha256']==sha(d/'checkpoints/model_5.pth')
