from core02 import *
from PIL import Image
from collections import Counter
def Y(rgb):
 x=np.array(rgb)/255
 return float(np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)@[.2126,.7152,.0722])
def ratio(a,b):return (max(a,b)+.05)/(min(a,b)+.05)
def native_image(k):
 x=pickle.load(open(root('S7',0,k)/'plan_targets.pkl','rb'))
 assert visual(x)==read(home/'images.json')[str(k)]
 return x['obs_g']['visual'][0,0]
images={str(k):native_image(k) for k in [4,8,12]}
images.update({s:np.asarray(Image.open(here02/(s+'_obs_g.png'))) for s in ['Red','redBlack','yellow']})
images.update({s:np.asarray(Image.open(jdir/(s+'_obs_g.png'))) for s in ['rim12','rim8']})
mask=(images['12']!=images['8']).any(-1)
rows02=[]
for c,x in images.items():
 assert np.array_equal(x[~mask],images['12'][~mask])
 colors=Counter(map(tuple,x[mask])).most_common(2)
 for j,part in enumerate(['fill','rim']):
  rgb,n=colors[0 if c=='Red' else j];y=Y(rgb)
  rows02.append(dict(color=c,part=part,rgb=' '.join(map(str,rgb)),Y=y,white=ratio(1,y),green=ratio(Y([144,238,144]),y),blue=ratio(Y([78,126,255]),y)))
write(here02/'rendered.csv',rows02)
