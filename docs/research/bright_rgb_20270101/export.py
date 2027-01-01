import pickle,hashlib,json,csv,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from collections import Counter
out=Path(__file__).resolve().parent
r=Path.home()/'adajepa-paper-b/docs/research/four36_20261228_0651'
pins=json.load(open(r/'images.json'))
data=[];success=[]
for hue,k,name in [(195,12,'cyan'),(15,8,'orange')]:
 f=Path.home()/'adajepa-visual-robustness/rep27/jobs'/f'S7_0_H{hue:03}V90'
 a=pickle.load(open(f/'plan_targets.pkl','rb'));data.append(a)
 b=list(csv.DictReader(open(f/'tasks.csv')));success.append([int(t['success']) for t in b])
 print(name,Counter(map(tuple,a['obs_0']['visual'][0,0].reshape(-1,3).tolist())).most_common(5))
 for i in range(50):
  for j,s in enumerate(['obs_0','obs_g']):
   x=a[s]['visual'][i,0];assert hashlib.sha256(x.tobytes()).hexdigest()==pins[str(k)][2*i+j]
   Image.fromarray(x).save(out/f"{name}_{i:02}_{['start','goal'][j]}.png")
for k in ['state_0','state_g']:assert np.array_equal(data[0][k],data[1][k])
print('cyan fails orange succeeds',np.where(np.subtract(*success)==-1))
print(data[0]['state_0'][:2])
with zipfile.ZipFile(out/'matched_rgb.zip','w') as z:
 for f in sorted(out.glob('*_??_*.png')):z.write(f,f.name)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,2,figsize=(8,11),layout='constrained')
for j,(a,label) in enumerate(zip(data,['Bright Cyan','Bright Orange'])):
 for i,key in enumerate(['obs_0','obs_0','obs_g']):
  ax=axes[i,j];im=a[key]['visual'][0,0]
  ax.imshow(im,interpolation='nearest');ax.axis('off')
  if i==1:ax.set_xlim(30.5,137.5);ax.set_ylim(197.5,90.5)
  ax.set_title([label+'   /   start','Start detail   ·   nearest pixel','Goal observation'][i],fontsize=13,color='#23334a')
fig.savefig(out/'comparison.png',dpi=168)
def Y(x):
 v=np.array(x)/255
 return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)@[.2126,.7152,.0722]
with open(out/'contrast.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['color','area','rgb','Y','white_gap','green_gap','blue_gap'])
 for col,interior,edge in [('Cyan',[68,223,255],[57,186,230]),('Orange',[255,120,68],[230,100,57])]:
  for area,x in [('fill',interior),('rim',edge)]:
   w.writerow([col,area,str(x),Y(x),*[abs(Y(x)-Y(v)) for v in [[255]*3,[144,238,144],[78,126,255]]]])
for a in data:print(Counter(map(tuple,a['obs_0']['visual'][0,0].reshape(-1,3).tolist())).most_common(10))
