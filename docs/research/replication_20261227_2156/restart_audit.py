from common27 import *
import torch
lockplan();out=[]
for m in ['C7-ref','S7-ref']:
 p=max((K/'retained'/m).glob('*.pth'),key=lambda f:int(f.stem))
 assert sha(p)==read(p.with_suffix('.json'))['hash']
 t=torch.load(p,map_location='cpu',weights_only=False)
 assert t['optimizer_steps']==300==t['partial_batch']
 a=read(K/'observations'/m/'300.json')
 h=lambda x:hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 required=['encoder_optimizer','predictor_optimizer','action_encoder_optimizer','factorial_inverse_optimizer']
 r=dict(model=m,step=t['optimizer_steps'],batch=t['partial_batch'],epoch=t['epoch'],checkpoint=sha(p),contains_weights=all(k in t for k in ['encoder','predictor','proprio_encoder','action_encoder','factorial_inverse_head']),optimizers=all(t[k]['state'] for k in required),rng_keys=sorted(t['rng_state']),rng_matches_after_forward=h(t['rng_state']['torch'])==a['rng'] and h(t['rng_state']['cuda'][0])==a['gpu_rng'],decision='Replay exact ON prefix and check uninterrupted updates 301 and 302 before use',sampler='deterministic slicer plus partial_batch',schedule='constant LR',precision='bf16 with no loss scaler expected')
 out.append(r)
save(M/'restart_audit.json',out)
