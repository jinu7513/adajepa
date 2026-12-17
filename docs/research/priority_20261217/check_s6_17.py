"""Exercise the native S6 runner including queue-parent admission. Stop before launching any trainer."""
from paths17 import *
import tempfile,types,s6
native=s6.native
spec=s6.init()
class Checked(Exception):pass
with tempfile.TemporaryDirectory(dir=A17) as d:
 root=Path(d);native.QUEUE=root
 for i in [1,2]:
  cid=jid('S6',i)
  path=root/'jobs'/cid/'status.json'
  path.parent.mkdir(parents=True)
  dump(path,dict(state='running',pid=os.getppid(),gpu=1))
  real=spec['rows'][i-1];root_i=root/str(i)
  altered=dict(spec,rows=[dict(real,output=str(root_i))])
  def read(p):
   if p==T/'protocol.json':return altered
   return load(p)
  native.read=read
  def inspect(cmd,**kw):
   assert Path(cmd[0])==Path(P) and cmd[1]=='train.py'
   assert cmd[2:-1]==native.command(real)[2:-1]
   assert kw['cwd']==L and cmd[-1]=='hydra.run.dir='+str(root_i)
   raise Checked()
  native.subprocess=types.SimpleNamespace(run=inspect,STDOUT=subprocess.STDOUT)
  os.environ.update(ADAJEPA_QUEUE_OWNS_GPU='1',CUDA_VISIBLE_DEVICES='1')
  try:native.run(cid)
  except Checked:pass
  else:raise RuntimeError('unexpected path')
  try:native.run(cid)
  except RuntimeError as e:assert 'Prior partial output' in str(e)
  else:raise RuntimeError('partial output was not protected')
  print('PASS',cid,'native command and partial output protection')
