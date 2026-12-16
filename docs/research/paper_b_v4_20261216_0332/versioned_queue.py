"""Replacement entry for an authorized handover only. Keep original locks, dependencies and fit IDs."""
from base4 import *
os.chdir(Y)
def version4(m,cmd):
 if m not in ('S7-SG','C7-SG','S7-ref','C7-ref'):return cmd
 j=read(K/f'{m}.spec.json')
 assert j['old']==sha(Y/'train_follow.py') and j['launcher']==sha(F/'launcher_v4.py') and j['observer']==sha(F/'instrument.py')
 assert j['command']==[cmd[0],str(F/'launcher_v4.py'),*cmd[2:]]
 return j['command']
q=(Y/'queue_follow.py').read_text()
k='   proc=subprocess.Popen(cmd,'
assert q.count(k)==1
q=q.replace(k,"   if k=='fit':cmd=version4(m,cmd)\n"+k)
compiled=compile(q,str(Y/'queue_follow.py'),'exec')
for model,spec in read('fit_specs.json').items():version4(model,spec['command'])
if sys.argv[1:]==['--authorized-handover']:
 assert not any((V/'fits'/m).exists() for m in ['C7-SG','S7-SG','C7-ref','S7-ref'])
 exec(compiled,globals())
else:print('Dry run only. No worker started.')
