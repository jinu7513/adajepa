from base import *
a={(r['regime'],r['seed'],r['color'],r['metric'],r['contrast']):r for r in rows(I/'contrasts.csv')}
b={(r['model'],r['seed'],r['color'],r['metric']):r for r in rows(I/'metrics.csv')}
lines=['# Inverse dynamics • original renders','[Decision memo](DECISION_MEMO.md) · [Bootstrap effects](contrasts.csv) · [Validated tasks](tasks.csv) · [Outstanding jobs](watch.csv)']
for regime in 'CSD':
 lines.extend(['## '+dict(C='Cross',S='Same',D='Single color')[regime],'Each comparison is inverse ON minus OFF. J is the residual effect minus the direct effect. The two-seed mean excludes discovery. Blank entries await valid pairs.'])
 for name,k in [('Action R² from observed displacement','actions_delta_observed_all_R2'),('Contact displacement RMSE from predictions','displacement_delta_predicted_contact_RMSE'),('Centered response NSE','response_NSE'),('Adaptive success (%)','success_pp')]:
  fmt='.3f' if k!='success_pp' else '.1f'
  def num(r,ci=False):
   if r is None:return '—'
   def show(q):return format(round(float(r[q]),6),fmt)
   return show('value')+(' ['+show('lo')+', '+show('hi')+']' if ci else '')
  lines.extend(['### '+name,'|Seed|Color|4|6|5|7|6 − 4|7 − 5|J|','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
  for i in ['0','1','2','rep']:
   for c in ['Default','Red','Red-Default']+(['Panel16'] if k=='response_NSE' else []):
    x=[b.get((regime+n,i,c,k)) for n in '4657']
    dif=[a.get((regime,i,c,k,t)) for t in ['delta0','delta1','J']]
    if any(x+dif):lines.append('|'+i+'|'+c+'|'+'|'.join([num(r) for r in x]+[num(r,True) for r in dif])+'|')
  lines.append('')
put(I/'RESULTS.md','\n'.join(lines).rstrip()+'\n')
