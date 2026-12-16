from v3 import *
g=prior();import torch
m,inv,opts=g['make']('C7')
print(m.predictor, m.emb_criterion)
a=torch.load(g['src'],map_location='cpu',weights_only=False)
print(a.keys(),g['src']);print(g['batch'](0)[0].shape)
print(list(V.glob('batch*')))
