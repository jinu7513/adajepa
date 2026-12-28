from common import *
def audit():
 r=locked()
 for f,h in r['pins'].items():assert sha(f)==h,f
 assert len(set(parents))==15 and set(parents).isdisjoint([int(np.load(t)['episode']) for t in train])
 frames=np.load(cache/'frames.npy',mmap_mode='r');s=np.load(cache/'states.npy')
 assert s.shape==(207,7)
 times=np.load(cache/'times.npy');err=[]
 for j,t in enumerate(train):
  b=np.load(t);np.testing.assert_array_equal(s[j*4:j*4+4],b['states'][times[j]])
 for j in range(192):
  z=frames[j,0]
  rc=np.where((z==[65,105,225]).all(-1))
  if len(rc[0]):err.append(float(np.linalg.norm(np.mean(rc,axis=1)[::-1]*512/224-s[j,:2])))
  for k,rgb in enumerate([(119,136,153),(255,0,0)]+[tuple(bytes.fromhex(row['hex'][1:])) for row in rows(X/'colors.csv')]):
   assert (frames[j,k]==rgb).all(-1).any(),(j,k)
 assert max(err)<20
 for j in range(15):
  b=dict(np.load(bf(j)));q=np.load(H/f'scene{j}.npz')
  assert np.array_equal(b['full_start'],np.broadcast_to(b['full_start'][0],(32,12)))
  assert np.array_equal(q['h'][:,:2],b['history'][0]) and np.array_equal(q['f'][:,:2],b['future']) and np.array_equal(q['goal'][:2],b['goal_image'])
  assert arrhash(b['contact'])==r['order'][j]['contact'] and b['contact'].shape==(32,5)
  assert arrhash(b['actions'])==r['order'][j]['candidates']
  assert [x[0] for x in read(H/f'scene{j}.json')['conditions'][9:]]==C[2:]
 save(out/'audit.json',dict(pins=len(r['pins']),frames=192,conditions=18,agent_visible=len(err),max_agent_centroid_distance=max(err),train_episodes=len(train),validation_episodes=len(parents),inputs={t:sha(cache/t) for t in ['frames.npy','states.npy','times.npy']},order=True))
if __name__=='__main__':audit()
