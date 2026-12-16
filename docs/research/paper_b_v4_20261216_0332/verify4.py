from base4 import *
import ast
for p in F.glob('*.py'):ast.parse(p.read_text())
for p in F.glob('*.csv'):
 a=rows(p);assert a and all(r.get('claim') and r.get('scope') for r in a),p
assert read('instrument_test.json')['observer']==sha('instrument.py')
for m in ['C7-SG','S7-SG','S7-ref','C7-ref']:
 assert read(K/f'{m}.spec.json')['launcher']==sha('launcher_v4.py')
assert len(rows('cost_components.csv'))==480
assert len(rows('color_starts.csv'))==315 and len(rows('object_starts.csv'))==630
assert len(rows('deferred.csv'))==13
assert len(rows('gradient_paths.csv'))>=7
assert all(abs(float(a['visual_share'])+float(a['proprio_share'])-1)<1e-6 for a in rows('cost_components.csv') if a['visual_share'])
assert all(float(r['direct_rel'])<1e-4 and float(r['identity_rel'])<1e-4 for r in rows('gradient_paths.csv'))
assert all(float(r['both'])==1 for r in rows('pair_audit.csv') if r['first'][0]==r['second'][0])
assert not (F/'PLAN.md').exists()
for p in F.glob('*.png'):assert p.stat().st_size>10000
print('Passed',len(list(F.glob('*.csv'))),'tables')
