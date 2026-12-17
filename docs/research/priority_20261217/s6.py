from paths17 import *
sys.path.insert(0,str(T))
import runner as native
def init():
 plan=A17/'s6_protocol.json'
 spec=load(plan)
 assert digest(T/'runner.py')==spec['runner_sha256']
 assert digest(G/'s6.py')==spec['adapter']
 # Versioned protocol view for the native runner only. Keep the original validators and parent check.
 rd,sha=native.read,native.digest
 native.read=lambda p:rd(plan if Path(p)==T/'protocol.json' else p)
 native.digest=lambda p:sha(plan if Path(p)==T/'protocol.json' else p)
 return spec
if __name__=='__main__':
 p=init()
 if sys.argv[1]=='--check':
  native.validate_inputs(p)
  for r in p['rows']:print(native.command(r)[-1])
 else:
  assert sys.argv[1] in [jid('S6',s) for s in (1,2)]
  native.run(sys.argv[1])
