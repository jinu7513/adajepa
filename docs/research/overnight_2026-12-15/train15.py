from pair15 import *
sys.path[:]=[str(L)]+[s for s in sys.path if s not in list(map(str,[J,T,A,O,L]))]
import runpy
m=sys.argv.pop(1)
assert [s for s in sys.argv if s.startswith('hydra.run.dir=')]==['hydra.run.dir='+str(folder(m))] and m in ('S6','S5','S4','P25','P50','P75')
if m.startswith('P'):patch(levels[m])
runpy.run_path(str(L/'train.py'),run_name='__main__')
