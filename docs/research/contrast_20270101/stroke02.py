import os,runpy
from env.pusht.pusht_env import DrawOptions,SpaceDebugColor
original=DrawOptions.draw_fat_segment
def black(self,a,b,radius,outline_color,fill_color):
 if tuple(fill_color.as_int()[:3]) in [(255,0,0),(57,186,230),(230,100,57)]:
  fill_color=SpaceDebugColor(0,0,0,255)
 return original(self,a,b,radius,outline_color,fill_color)
if __name__=='__main__':
 if os.environ['MODE02']=='redBlack':DrawOptions.draw_fat_segment=black
 runpy.run_path('plan.py',run_name='__main__')
