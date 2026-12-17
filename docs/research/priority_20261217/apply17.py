from paths17 import *
import handover17 as ho
assert load(A17/'verification.json')['deps']==18
assert load(manifest)==load(old/manifest.name)
assert all(ho.identity(v['pid'])==v for v in load(A17/'owners.json').values())
assert [status(j).get('state') for j in load(manifest)[:4]]==['complete','complete','running','running']
assert load(V/'review.json')['state']=='waiting_overnight'
assert [j['key'] for j in load(N/'manifest.json')['jobs'] if j['state']=='running']==['P50_0_train']
for f in ['launch.sh','worker.py']:assert digest(D17/f)==digest(old/f)
pins=[D17/'worker.py',N/'worker15.py',Y/'queue_follow.py',T/'runner.py',T/'protocol.json',N/'resolved.json',Y/'fit_specs.json',G/'AMENDMENT.md']
pins+=[G/f for f in ['paths17.py','joint17.py','zero17.py','plan17.py','s6.py','handover17.py','start17.sh']]
pins+=[A17/f for f in ['joint.json','owners.json','s6_protocol.json','policy.json']]
dump(A17/'pins.json',{str(p):digest(p) for p in pins})
dump(manifest,load(A17/'joint.json'))
assert digest(manifest)==digest(A17/'joint.json')
shim=D17/'launch.sh.tmp17'
shim.write_text('#!/bin/bash\nset -eu\nexec "'+str(G/'start17.sh')+'"\n')
shim.chmod(0o755);shim.replace(D17/'launch.sh')
subprocess.run([str(G/'start17.sh')],check=True)
