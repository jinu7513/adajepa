import json
import os,sys,runpy
import numpy as np
import pygame
from env.pusht.pusht_env import DrawOptions,SpaceDebugColor
from env.pusht.pusht_wrapper import PushTWrapper
colors={'rim12':'#39BAE6','rim8':'#E66439','jump':'#267C99','ramp':'#267C99'}
def rgb(mode,t):
 if mode.startswith('rim'):return tuple(pygame.Color(colors[mode]))[:3]
 a=float(t>25) if mode=='jump' else min(1,max(0,(t-25)/50))
 return tuple(round(x+(y-x)*a) for x,y in zip((38,124,153),(57,186,230)))
orig=DrawOptions.draw_fat_segment
def rim(self,a,b,radius,outline_color,fill_color):
 if tuple(fill_color.as_int()[:3]) in [(57,186,230),(230,100,57)]:
  fill_color=SpaceDebugColor(0,0,0,255)
 return orig(self,a,b,radius,outline_color,fill_color)
def install(mode):
 if mode.startswith('rim'):
  DrawOptions.draw_fat_segment=rim
  return
 roll=PushTWrapper.rollout;step=PushTWrapper.step
 def replay(self,seed,init_state,actions):
  self.clock01=0
  self.live01=getattr(self,'prepared01',False)
  self.prepared01=True
  result=roll(self,seed,init_state,actions)
  if self.live01 and "TRACE01" in os.environ:
   for n in (25,26,30,50,75):
    if n<=len(actions) and not getattr(self,"seen%d"%n,False):
     im=result[0]["visual"][n]
     with open(os.path.join(os.environ["TRACE01"],str(int(seed))+".jsonl"),"a") as f:
      f.write(json.dumps([n,rgb(mode,n),int((im==rgb(mode,n)).all(-1).sum())])+chr(10))
     setattr(self,"seen%d"%n,True)
  return result
 def advance(self,action):
  if getattr(self,'live01',False):
   self.clock01+=1
   color=pygame.Color(*rgb(mode,self.clock01))
   for s in self.block.shapes:s.color=color
  return step(self,action)
 PushTWrapper.rollout=replay;PushTWrapper.step=advance
if __name__=='__main__':
 install(os.environ['PAINT01'])
 runpy.run_path('plan.py',run_name='__main__')
