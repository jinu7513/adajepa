from env5 import *
import colorsys,datetime,math
from PIL import Image,ImageDraw
assert not (X/'freeze.json').exists()
old=read(F/'color_controls.json')['paints']
exec((F/'paints.py').read_text().split('def xyz')[1].split('grid=')[0].join(['def xyz','']).split('base=')[0])
used={tuple(v['rgb']) for v in old.values()}
for d in range(360):
 grid=[(h,(15+d+45*h)%360,v,tuple(math.floor(255*x+.5) for x in colorsys.hsv_to_rgb(((15+d+45*h)%360)/360,.75,v))) for v in [.6,.9] for h in range(8)]
 if not used.intersection(t[-1] for t in grid):break
img=Image.new('RGB',(800,200));a=ImageDraw.Draw(img);rs=[]
for i,(k,h,v,rgb) in enumerate(grid):
 c='#%02X%02X%02X'%rgb
 y=xyz(rgb)[1]
 def contrast(n):
  z=xyz(old[n]['rgb'])[1];return (max(z,y)+.05)/(min(z,y)+.05)
 rs.append(dict(id=i,hue=h,saturation=.75,value=v,hex=c,Y=y,agent=contrast('agent'),background=contrast('white'),nearest_train=min(np.linalg.norm(lab(rgb)-lab(old[t]['rgb'])) for t in ['default','blue','green']),preselect=int(k in [0,4])))
 x=100*k;j=100*(i//8);a.rectangle((x,j,x+99,j+99),fill=rgb);a.text((x+10,j+70),c,fill='white')
img.save(X/'swatches.png');write(X/'colors.csv',rs)
shutil.copy(N/'tasks.csv',X/'cohort.csv')
save(X/'bank.json',{p.name:sha(p) for p in sorted(bank.glob('start_*.npz'))})
t=datetime.datetime.now().astimezone()
put(X/'PLAN_V5.md',f"""# Paper B v5 · {t.isoformat()} EST · {t.astimezone(datetime.timezone.utc).isoformat()} UTC

Evidence cutoff c7ead0a. Actual HEAD {subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}. All v3/v4 discoveries, previous SG18 results including C7-SG and all reported seeds are retrospective. Unseen S7-SG endpoints, SG deployments, seed 2 S6/C0/C6/D6, new colors and new decompositions frozen here. Keep Dec 17 rules including C0 Red mean across seeds 1 and 2 ≥20 pp and lower bound >0. Missing remains pending. Preserve failed gates. D6 log ratio is post hoc. No new multiplicity claims.

Primary offline outcome S7 Red block regret RD minus RR, with top-1 switch. DD RD DR RR use Default/Red mean relative to own goal then Default/Red centered response. Hold Red nonvisual cost fixed. True native color costs use own nonvisual. Terminal H1 cost = squared visual sum /384 + proprioceptive sum /10. Physical block cost = xy squared /400 + wrapped angle squared /(pi/9)^2. Combined adds agent xy squared /400. Average exact minimizing ties, stable ascending ID for local diagnostics, compare minimizer sets. Flat denominator undefined, near flat range ≤1e-10 or denominator ≤1e-12. FP64 identity atol 1e-9 rtol 1e-8, FP32 1e-4. Report missing arrays, do not impute. A_dec uses pooled squared pairwise gap changes / Default squared gaps. Compare predicted change to zero change. H5 separate.
Shared 10000 cluster draws RNG 1215 across 15 starts or 48 episodes. Pool before ratios then equal run means. Percentile 95% conditional on runs. Report deletion sensitivity. Cross SG minus ON Red primary control, also Default and Red minus Default. F at epoch 5 primary D_C, secondary A, signs D_C>0 and D_S<0 both required. D_pair lower bound D_C+F_S−1. No mediation claim. Balanced skip identity and separate projections on TRAIN only, full-state Adam only. Timing after 300 exploratory.
Panel HSV 15+45k degrees, saturation .75 and values .60/.90, round half up to sRGB bytes, rotate all hues by one degree until no reference collision. Lock first/fifth hues at both levels for optional deployment. Primary equal panel mean U_D(S7)−U_D(C7)>0 across training seeds 0–2, S7 tracking below one secondary. No generalization beyond this panel. Closed-loop substitution OFF versus OFF with sham remains separate. No unallocated GPU launches.
""")
save(X/'freeze.json',{k:sha(X/k) for k in ['PLAN_V5.md','colors.csv','swatches.png','cohort.csv','bank.json']})
