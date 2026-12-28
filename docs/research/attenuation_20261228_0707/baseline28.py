from probes28 import *
def main():
 locked();summ=collections.defaultdict(list)
 states=np.load(cache/'states.npy')[:192].astype(float).reshape(48,4,7)
 truth=targets(states[:,:-1].reshape(-1,7),states[:,1:].reshape(-1,7))
 f,a=ridge(truth['agent_delta'],truth['block_delta'],np.repeat(np.arange(48),3))
 b=[banks(j) for j in range(15)]
 contact=np.stack([t['contact'].any(-1) for t in b])
 test=targets(np.stack([t['start'] for t in b]).astype(float),np.stack([t['end'] for t in b]).astype(float))
 true=test['block_delta'];agent=f(test['agent_delta']);n=draw@contact.sum(1)
 def mse(x):return (draw@((sq(x-true)*contact).sum(1)/2))/n
 bm=mse(agent);zero=mse(0)
 for m,i in fits:
  d=collections.defaultdict(lambda:np.zeros(15))
  for r in rows(cache/f'errors_{m}_{i}.csv'):
   if r['target'] in ['block_delta','block_extra'] and r['mode']=='within' and r['group']=='contact':
    d[r['color'],r['target'],r['source']][int(r['start'])]=float(r['sse'])
  for c in C:
   for src in ['observed','predicted']:
    full=draw@d[c,'block_extra',src]/n;raw=draw@d[c,'block_delta',src]/n
    for t,v in dict(agent_only_rmse=np.sqrt(bm),zero_rmse=np.sqrt(zero),agent_minus_full_mse=bm-full,agent_minus_full_rmse=np.sqrt(bm)-np.sqrt(full),zero_minus_visual_rmse=np.sqrt(zero)-np.sqrt(raw)).items():summ[m,c,src+'_'+t].append(v)
 summarize(summ,'agent_control.csv')
if __name__=='__main__':main()
