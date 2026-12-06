from pathlib import Path
import ast
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
source=Path('/home/jinwoo/adajepa-point-maze/env/pointmaze/maze_model.py')
def string(n):
 if isinstance(n,ast.Constant):return n.value
 if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Add):return string(n.left)+string(n.right)
 raise ValueError('Unexpected maze syntax')
values={n.targets[0].id:string(n.value) for n in ast.parse(source.read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['MEDIUM_MAZE','MEDIUM_MAZE_EVAL']}
fig,axs=plt.subplots(1,2,figsize=(8,4))
for ax,key,title in zip(axs,['MEDIUM_MAZE','MEDIUM_MAZE_EVAL'],['Training / original Medium','One held-out evaluation layout']):
 grid=np.array([[c=='#' for c in row] for row in values[key].split('\\')],dtype=int)
 ax.imshow(grid,cmap='Greys',vmin=0,vmax=1,interpolation='nearest');ax.set_title(title);ax.set_xticks(range(8));ax.set_yticks(range(8));ax.set_xlabel('Map column');ax.set_ylabel('Map row')
fig.suptitle('Walls in black; free cells in white. Goals sampled separately in each layout.',fontsize=10)
fig.tight_layout();fig.savefig(Path(__file__).parent/'maze_layouts.png',dpi=160)
