from base4 import *
from scipy.optimize import minimize
def xyz(rgb):
 x=np.asarray(rgb,float)/255
 x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
 return x@np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.072175],[.0193339,.119192,.9503041]]).T
def lab(rgb):
 x=xyz(rgb)/[.95047,1,1.08883]
 a,b,c=np.moveaxis(np.where(x>(6/29)**3,np.cbrt(x),x/(3*(6/29)**2)+4/29),-1,0)
 return np.stack([116*b-16,500*(a-b),200*(b-c)],-1)
def dist(x,y):return np.linalg.norm(x-y,axis=-1)
base=dict(agent=[65,105,225],default=[119,136,153],blue=[0,61,153],green=[0,107,60],violet=[130,62,181],red=[255,0,0],white=[255]*3,lightgreen=[144,238,144])
grid=np.array(list(itertools.product([*range(0,256,8),255],repeat=3)))
Yg=xyz(grid)[:,1];lg=lab(grid)
def select(start,target):
 x=base[start];dy=np.abs(Yg-xyz(x)[1])
 change=lambda c:dist(lg,lab(base[c]))-dist(lab(x),lab(base[c]))
 s=change(target)-2*abs(change('default'))-abs(change('white'))-100*dy
 s[dy>.02]=-np.inf
 return grid[s.argmax()].tolist()
choice=dict(alt=select('agent','violet'),novel=select('violet','agent'))
palette=np.array([base[k] for k in ['default','blue','green']])
def info(v):
 h=minimize(lambda w:float(sq(w@palette-v)),np.ones(3)/3,method='SLSQP',bounds=[(0,1)]*3,constraints={'type':'eq','fun':lambda w:w.sum()-1})
 return dict(rgb=v,Y=xyz(v)[1],lab=lab(v).tolist(),hull_rgb=float(np.sqrt(h.fun)),distances={k:dict(rgb=float(dist(np.array(v),u)),lab=float(dist(lab(v),lab(u))),contrast=(max(xyz(v)[1],xyz(u)[1])+.05)/(min(xyz(v)[1],xyz(u)[1])+.05)) for k,u in base.items()})
lock=dict(claim='H4/B2',plan=sha('PLAN_V4.md'),grid_codes=[*range(0,256,8),255],grid_n=len(grid),selection=choice,paints={k:info(v) for k,v in {**base,**choice}.items()},conversion=sha(__file__))
if Path('color_controls.json').exists():assert read('color_controls.json')==lock
else:save('color_controls.json',lock)
print(choice)
