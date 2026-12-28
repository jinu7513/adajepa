from queue27 import *
lockplan()
f=O/'queue.json';a=read(f);before=ident(a)
files=[M/v for v in ['device28.py','replay28.py','backend_probes.csv','gate27.py']]+[L/'models/visual_world_model.py',L/'models/encoder/resnet.py',L/'scripts/transition_geometry/counterfactual.py']
t=job('ref28',0,'toggle',[sys.executable,str(M/'device28.py')],files)
if t not in a:
 current=[j for j in a if (O/'jobs'/j['id']/'active.json').exists() and not any((O/'jobs'/j['id']/r).exists() for r in ['done.json','failed.json'])]
 assert [j['id'] for j in current]==['C7-SG_1_fit']
 pos=a.index(current[0])+1
 assert a[pos]['id']=='C7-SG_1_selection' and not (O/'jobs'/a[pos]['id']).exists()
 assert not any(j['id']==t['id'] for j in a)
 backup=O/'ref28/queue_before.json'
 if not backup.exists():save(backup,a)
 assert read(backup)==a==read(f)
 save(f,a[:pos]+[t]+a[pos:])
 assert [j for j in read(f) if j!=t]==a
 add([])
 save(M/'toggle_reservation.json',dict(time=stamp(),before=before,after=ident(read(f)),behind=current[0]['id'],inserted=t['id'],pins=t['pins']))
print([j['id'] for j in read(f)][11:14])
