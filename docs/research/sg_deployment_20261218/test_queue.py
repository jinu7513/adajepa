"""CPU-only tests for reservation and paired analysis invariants."""
from dispatch import *
from unittest.mock import patch
from deployment import interval
check_duplicate()
dep=read(W/'priority17/policy.json')['dependencies'][0]
with patch('dispatch.read',side_effect=[{'jobs':[dict(dep,state='queued')]},{'dependencies':[dep]}]):
 assert pending_replications()
with patch('dispatch.read',side_effect=[{'jobs':[dict(dep,state='complete')]},{'dependencies':[dep]}]):
 assert not pending_replications()
with patch('dispatch.read',side_effect=[{'jobs':[dict(model='C7-SG',kind='default',seed=0)]},{'jobs':[]},{'dependencies':[]}]):
 try:check_duplicate()
 except ValueError:pass
 else:raise AssertionError('duplicate accepted')
for m in models:
 a,b=[command(m,c,E/'test') for c in ('redBlock','violet')]
 assert [(x,y) for x,y in zip(a,b) if x!=y]==[('env_kwargs_override={color: Red}','env_kwargs_override={color: "#823EB5"}')]
w=weights(ev.episodes)
for value in (0,25,-25):
 np.testing.assert_allclose(list(interval(np.full(50,value),w).values()),value)
print('PASS replication priority, deduplication, Violet template, paired intervals')
