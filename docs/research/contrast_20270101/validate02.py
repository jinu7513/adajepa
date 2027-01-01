from run02 import *
import csv
def readcsv(s):return rows(here02/(s+'.csv'))
assert pins()==read(spec02)['pins']
assert len(readcsv('probes'))==864 and len(readcsv('energies'))==810
assert len(readcsv('metrics'))==1944 and len(readcsv('offline_changes'))==1296
live=read(here02/'live.json')
assert len({r['physical'] for r in live.values()})==1
assert len({tuple(r['rgb']) for r in live.values()})==3
jobs02=readcsv('jobs');out=readcsv('tasks');res=readcsv('joint')
assert len(res)==72 and len(jobs02)==24
assert len(out)==50*(30+sum(r['state']=='verified' for r in jobs02))
assert len(set((r['model'],r['seed'],r['color'],r['task']) for r in out))==len(out)
for r in res:
 samples=[t for t in out if t['model']==r['model'] and t['color']==r['color'] and t['seed'] in (['1','2'] if r['seed']=='rep' else [r['seed']])]
 if len(samples)<int(r['n']):assert not r['success_pct'];continue
 assert len(samples)==int(r['n'])
 assert int(r['n_success'])==sum(int(t['success']) for t in samples)
 assert np.isclose(float(r['success_pct']),100*int(r['n_success'])/len(samples))
for r in readcsv('effects'):
 if r['gains']:assert np.isclose(float(r['change_pp']),2*(int(r['gains'])-int(r['losses'])))
for f in ['tasks','joint','effects','offline_changes','metrics','probes','energies','jobs']:
 assert 'nan' not in (here02/(f+'.csv')).read_text().lower()
print('PASS',len(out),'outcomes, 54 offline cells, 864 pose readouts')
