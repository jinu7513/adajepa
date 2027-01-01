import sys
from pathlib import Path
here02=Path(__file__).resolve().parent
sys.path.insert(0,str(here02.parent/'boundary_20270101'))
from core01 import *
cache02=W/'contrast01'
paints={'redBlack':'Red','yellow':'#E6E639'}
conditions=['Default','Red','redBlack','4','12','rim12','yellow','8','rim8']
existing={'Default':0,'Red':1,'4':9,'12':17,'yellow':14,'8':13}
newjobs=[(m,i,c) for i in range(3) for c in paints for m in ['S7','C7']]
def dest(m,i,c):return cache02/f'{m}_{i}_{c}'
def custom(m,i,c):
 a=cmd(m,i,12);a[1]=str(here02/'stroke02.py')
 a[-2]='env_kwargs_override={color: "'+paints[c]+'"}';a[-1]='hydra.run.dir='+str(dest(m,i,c))
 return a
def config(m,i,c):return dict(cfg(m,i,12),env_kwargs_override=dict(color=paints[c]))
contrasts=[('rim12','12'),('redBlack','Red'),('rim8','8'),('4','12'),('yellow','4'),('yellow','8')]
