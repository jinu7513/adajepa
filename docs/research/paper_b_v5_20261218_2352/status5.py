from env5 import *
check()
prod=read(X/'production_check.json')
assert all(not r['mismatch'] for r in prod)
n=len(prod)
assert len(rows(X/'decision_starts.csv'))==15*n and len(rows(X/'decision_candidates.csv'))==15*32*n
assert len({r['hex'] for r in rows(X/'colors.csv')})==16
anchors={r['metric']:float(r['mean']) for r in rows(X/'decision_paired.csv') if r['model']=='S7'}
np.testing.assert_allclose([anchors[k] for k in ['response','swap','RR_block','RD_block']],[.365,.666,5.307,5.355],atol=.00051)
info=[]
def add(name,state,owner,dependency):info.append(dict(workstream=name,state=state,owner=owner,dependency=dependency))
add('H1 decisions','verified','decision.py and validate5.py',f'{n} fitted runs verified with native objective')
add('H5 terminal','verified seed 0','v5_five','Independent bank. See five_summary.csv for completed models')
add('physical probes','verified temporal and H1','v5_physcolor','H1 includes Violet')
add('SG comparison','verified seed 0','pb17_gpu0 and pb4retain','Same SG epoch 5 and Same matched reference')
add('replication','verified seeds 1 and 2','pb17_gpu1 pb17_gpu2 pb17_gpu0 pb16_C0_v3','Seed 2 gates and deployment completion')
for j in read(E/'queue.json')['jobs']:add(j['model']+' '+j['color'],j['state'],'pb18_sg',j['stage']+' / '+j['id'])
add('balanced gradient','partial','v5_gradient','Inspect gradient_paths.csv per update. Only passing VJPs support interpretation')
add('CPU full Adam','partial','v5_adam','Reported virtual steps isolate encoder Adam. Full CPU branch outputs published separately after forward and gradient checks')
add('new panel','running' if not (X/'color_paired.csv').exists() else 'primary complete, see panel_audit.csv','v5_panel0/1/2',str(len(list(H.glob('panel_*_*.json'))))+' complete start caches. Publish only complete 15-start runs.')
add('SG 1 and 2','prepared','operator allocation','Hydra checks only. No new GPU allocation or launch')
add('early and delayed','pending','P3','Resume parity from update 300 and authorization')
add('Closed-loop response substitution','pending','P3','Privileged on-trajectory renderer, replay, sham and added evaluation budget')
add('physical evaluator replay','pending','P1','Offline production score replay passed. No independent GPU closed-loop replay')
add('fresh predictor','conditional','P4','18 historical n8192 candidates. Revalidate shared data before reusing. 18 additional fits if compatible')
add('small initialization / alpha / second task','conditional','P4','Replication, timing and allocation')
write(X/'status.csv',info)
save(X/'validation.json',dict(freeze=read(X/'freeze.json'),native_top_mismatches=sum(len(r['mismatch']) for r in prod),production_vectors=n*60,anchor_check=True,paired_draws=10000,episodes=48,starts=15,grid=16,history='Known SG18 and earlier observations remain retrospective',availability='See status.csv'))
write(X/'artifacts.csv',[dict(name=p.with_suffix('.npz').name,sha256=read(p)['hash'],root=str(H)) for p in sorted(H.glob('*.json')) if 'hash' in read(p) and p.with_suffix('.npz').exists()])
