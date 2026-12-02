"""Offline interactive3D PCA; same train-default bases as2D v4 figures."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'/tmp/adajepa-pca3d-deps')
from plotly.offline import get_plotlyjs
from scripts.factorial16 import OUT,sha256
from scripts.probe_transition_subspaces import REPLAYS
ROOT=OUT/'transition_geometry_followup/20261201_v2';DEST=ROOT/'pca_visualization_v4/3d';DEST.mkdir(parents=True,exist_ok=True)
IDS=['C5','C6','C7','D7'];payload={};metrics=[];provenance={}
for name in IDS:
 p=ROOT/'exact_pose_probes_v4'/name;f=dict(np.load(p/'features.npz'));b=dict(np.load(p/'pca.npz'))
 assert json.loads((p/'results.json').read_text())['protocol']['version']=='exact-pose-probe-v4'
 provenance[name]={k:sha256(p/k) for k in ['features.npz','pca.npz']}
 for key in ['physical_state','physical_delta','episode','transition']:assert np.array_equal(f['default_'+key],f['redBlock_'+key])
 coords={};fractions={}
 for key in ['z','observed_delta','predicted_delta']:
  source='z' if key=='z' else 'observed_delta';train=f['train_'+source].astype(float);mean=train.mean(0)
  basis=b['state_pca_basis'] if key=='z' else b['observed_transition_pca_basis']
  assert np.allclose(basis[:,:3].T@basis[:,:3],np.eye(3),atol=1e-7)
  power=np.linalg.svd(train-mean,compute_uv=False)**2
  fractions[key]=[float(power[:k].sum()/power.sum()) for k in [2,3]]
  coords[key]={c:((f[c+'_'+key]-mean)@basis[:,:3]).tolist() for c in ['default','redBlock']}
  diff=f['redBlock_'+key]-f['default_'+key];den=np.square(diff).sum();visible=None if den<=1e-20 else float(np.square(diff@basis[:,:3]).sum()/den)
  metrics.append(dict(model=name,feature=key,basis_fit=source,train_variance_top2=fractions[key][0],train_variance_top3=fractions[key][1],color_difference_energy_visible_top3=visible))
 payload[name]=dict(coords=coords,fractions=fractions)
 if name==IDS[0]:ref=f
 else:
  assert np.array_equal(ref['default_episode'],f['default_episode']);assert np.array_equal(ref['default_transition'],f['default_transition'])
traces={int(np.load(p)['episode']):np.load(p)['states'] for p in REPLAYS.glob('val_*.npz')}
pusher=np.array([traces[int(ep)][int(t)*5,:2] for ep,t in zip(ref['default_episode'],ref['default_transition'])])
meta=dict(episode=ref['default_episode'].tolist(),transition=ref['default_transition'].tolist(),block_x=ref['default_physical_state'][:,0].tolist(),block_y=ref['default_physical_state'][:,1].tolist(),block_angle=(np.rad2deg(ref['default_physical_state'][:,2])%360).tolist(),pusher_x=pusher[:,0].tolist(),pusher_y=pusher[:,1].tolist(),contact=ref['default_contact'].astype(int).tolist())
(DEST/'plotly.min.js').write_text(get_plotlyjs())
(DEST/'scores.json').write_text(json.dumps(dict(models=payload,metadata=meta),allow_nan=False))
(DEST/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
(DEST/'protocol.json').write_text(json.dumps(dict(source_sha256=provenance,pca_fit='train/default, centered, no whitening',state_basis='train state PCA',transition_basis='train observed-delta PCA for BOTH observed and predicted deltas',n=270,trajectories=15,train_n=864,model_axes='separate; do not compare directions across models'),indent=2))
html='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Latent PCA3D — corrected v4</title><script src="plotly.min.js"></script><style>body{font:15px system-ui;background:#f5f7fa;color:#172b4d;margin:24px}h1{font-size:24px}select,label{margin:6px}#controls{padding:12px;background:white;position:sticky;top:0;z-index:2;border-radius:8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.plot{height:510px;background:white}p{max-width:1100px;line-height:1.5}.note{color:#526277}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style><h1>3D PCA: 상태·변화·색상 비교</h1><p>마우스로 회전 · 휠로 확대. 동일한15개 validation trajectory의270개 window. PCA는 각 모델의 default 학습 데이터로만 계산했습니다. 모델 간 축 방향은 직접 비교할 수 없습니다.</p><div id="controls"><label>표현 <select id="feature"><option value="z">State</option><option value="observed_delta">Observed transition</option><option value="predicted_delta">Predicted transition (observed PCA축)</option></select></label><label>점 색상 <select id="color"><option value="appearance">Appearance: default/red</option><option value="block_x">Block x</option><option value="block_y">Block y</option><option value="block_angle">Block angle (degrees)</option><option value="pusher_x">Pusher x</option><option value="pusher_y">Pusher y</option><option value="contact">Contact</option></select></label><label>표시 <select id="domain"><option value="both">default + red</option><option value="default">default</option><option value="redBlock">red</option></select></label><label>Trajectory <select id="episode"><option value="all">전체</option></select></label><label><input id="links" type="checkbox" checked>동일 물리 상태/변화 연결</label><button id="reset">시점 초기화</button></div><p class="note">State 패널의 %는 train-state 분산, transition 패널의 %는 train-observed-transition 분산입니다. 세 축에 보이지 않는 정보도 있습니다. Contact는 실제 다음5 control 구간의 접촉이며 predicted contact를 의미하지 않습니다. RGB는 appearance 표시 모드에서만 실제 물체 색상 조건을 뜻합니다.</p><div class="grid"><div class="plot" id="C5"></div><div class="plot" id="C6"></div><div class="plot" id="C7"></div><div class="plot" id="D7"></div></div><script>
const DATA=__DATA__, META=__META__, MODELS=['C5','C6','C7','D7'];let resetIndex=0;
for(const ep of [...new Set(META.episode)]){let opt=document.createElement('option');opt.value=ep;opt.textContent='episode '+ep;document.getElementById('episode').append(opt)}
function draw(){const feature=document.getElementById('feature').value,color=document.getElementById('color').value,domain=document.getElementById('domain').value,episode=document.getElementById('episode').value,links=document.getElementById('links').checked;
const indices=META.episode.map((_,i)=>i).filter(i=>episode==='all'||META.episode[i]===Number(episode));
for(const model of MODELS){const d=DATA[model],co=d.coords[feature],traces=[];
if(links&&domain==='both'){let x=[],y=[],z=[];for(let i of indices){for(let c of ['default','redBlock']){x.push(co[c][i][0]);y.push(co[c][i][1]);z.push(co[c][i][2])}x.push(null);y.push(null);z.push(null)}traces.push({type:'scatter3d',mode:'lines',x,y,z,line:{color:'#a5adb8',width:1},opacity:.45,hoverinfo:'skip',showlegend:false})}
for(const c of ['default','redBlock']){if(domain!=='both'&&domain!==c)continue;const pointColors=color==='appearance'?(c==='default'?'#2678b5':'#d44253'):indices.map(i=>META[color][i]);const max=color==='block_angle'?360:color==='contact'?1:512;
traces.push({type:'scatter3d',name:c,mode:episode==='all'?'markers':'lines+markers',x:indices.map(i=>co[c][i][0]),y:indices.map(i=>co[c][i][1]),z:indices.map(i=>co[c][i][2]),line:{color:c==='default'?'#2678b5':'#d44253',width:3},marker:{size:3.5,opacity:.85,symbol:c==='default'?'circle':'diamond',color:pointColors,colorscale:color==='block_angle'?'HSV':'Viridis',cmin:0,cmax:max,showscale:color!=='appearance'&&(c==='default'||domain==='redBlock'),colorbar:{thickness:12,title:{text:color}}},customdata:indices.map(i=>[META.episode[i],META.transition[i],META.block_x[i],META.block_y[i],META.contact[i]]),hovertemplate:'episode %{customdata[0]} / step %{customdata[1]}<br>PC1 %{x:.3f}; PC2 %{y:.3f}; PC3 %{z:.3f}<br>block (%{customdata[2]:.1f}, %{customdata[3]:.1f})<br>contact %{customdata[4]}<extra>'+c+'</extra>'});}
// Fixed limits across domains and all episodes; observed/predicted share limits.
let pool=(feature==='z'?['z']:['observed_delta','predicted_delta']).flatMap(k=>['default','redBlock'].flatMap(c=>d.coords[k][c]));let ranges=[0,1,2].map(j=>{let values=pool.map(p=>p[j]),lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.04,.001);return [lo-pad,hi+pad]});let pct=d.fractions[feature];
Plotly.react(model,traces,{title:{text:model+' · PC1–3 '+(100*pct[1]).toFixed(1)+'% (PC1–2 '+(100*pct[0]).toFixed(1)+'%)',font:{size:16}},margin:{l:0,r:0,b:0,t:45},legend:{x:0,y:1},scene:{xaxis:{title:{text:'PC1'},range:ranges[0]},yaxis:{title:{text:'PC2'},range:ranges[1]},zaxis:{title:{text:'PC3'},range:ranges[2]},aspectmode:'data',camera:{eye:{x:1.4,y:1.4,z:1.1}}},uirevision:feature+'_'+resetIndex},{responsive:true,displaylogo:false});}}
for(const id of ['feature','color','domain','episode','links'])document.getElementById(id).addEventListener('change',draw);document.getElementById('reset').onclick=()=>{resetIndex++;draw()};draw();</script></html>'''
html=html.replace('__DATA__',json.dumps(payload,allow_nan=False)).replace('__META__',json.dumps(meta,allow_nan=False));(DEST/'index.html').write_text(html)
for feature in ['z','observed_delta']:
 fig=plt.figure(figsize=(13,10));
 for j,name in enumerate(IDS):
  ax=fig.add_subplot(2,2,j+1,projection='3d');d=payload[name];co={k:np.array(v) for k,v in d['coords'][feature].items()}
  for c,col in [('default','#2678b5'),('redBlock','#d44253')]:
   v=co[c];ax.scatter(*v.T,s=7,alpha=.65,c=col,label=c,depthshade=False)
  for a,b in zip(co['default'],co['redBlock']):ax.plot(*np.column_stack([a,b]),color='gray',alpha=.15,lw=.5)
  allpoints=np.concatenate(list(co.values()));extent=np.ptp(allpoints,axis=0);ax.set_box_aspect(np.maximum(extent,1e-6));ax.view_init(elev=22,azim=38)
  ax.set_title(f'{name}: PC1–3 {d["fractions"][feature][1]:.1%} train variance');ax.set_xlabel('PC1');ax.set_ylabel('PC2');ax.set_zlabel('PC3');ax.legend(fontsize=8)
 fig.suptitle(f'{"State" if feature=="z" else "Observed transition"} PCA3D — fixed train/default basis per model',fontsize=14);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(DEST/f'{feature}_paired_3d.{ext}',dpi=170)
 plt.close(fig)
(DEST/'README.md').write_text('Open index.html in a browser. Offline: plotly.min.js must remain next to index.html. Interactive rotation, appearance/physical coloring, matched-domain overlay, and episode trajectory selection. A single selected episode shows temporal lines; all-episode view never connects separate trajectories. Both observed and predicted transitions use the train-observed basis, never separate fitting.3D is a projection, not an intrinsic dimension claim. Physical coordinate colors use fixed ranges. Predicted-panel explained variance describes observed train basis, not predicted variance. Source hashes and exact scores saved.\n')
print(json.dumps(metrics,indent=2));print(DEST)
