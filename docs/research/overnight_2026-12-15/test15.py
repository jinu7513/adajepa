from common15 import *
import worker15 as w
def run():
 w.plan();q=w.Q['jobs']
 assert [j['model'] for j in q if j['kind']=='train']==['S6','P50','S5','S4','P25','P75']
 assert all(j['seed']==0 for j in q if j['kind']=='train')
 ids=[j['id'] for j in q];w.plan();assert ids==[j['id'] for j in w.Q['jobs']]
 assert read('pair_test.json')['passed'] and read('smoke.json')['passed']
 assert len(rows('tasks.csv'))==50 and len(set(r['episode'] for r in rows('tasks.csv')))==48
 assert all(r['scope']=='0' for r in rows('seed0.csv'))
 for a,b,k,v in [('SD','0-7','redBlock',60),('CD','6-7','redBlock',54),('CD','0-7','Red-Default',44)]:
  r=next(r for r in rows('seed0.csv') if (r['contrast'],r['pair'],r['Y'])==(a,b,k));assert float(r['I'])==v
 for m,nse in [('S7',.431),('C7',1.248),('D7',1.179)]:
  r=next(r for r in rows('mechanism_means.csv') if (r['model'],r['mode'],r['bank'])==(m,'joint','H1'))
  assert abs(float(r['NSE'])-nse)<.001
 assert len(rows('physical_costs.csv'))==480 and len(rows('legacy.csv'))==270
 assert len(rows('physical.csv'))==4050
 assert len(rows('seed0.csv'))==252
 print('Validated schedules, pairing, loss, 50 IDs, matched interactions, joint H1 and frozen rankings')
if __name__=='__main__':run()
