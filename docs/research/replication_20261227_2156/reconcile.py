from worker import *
def recover():
 for j in read(O/'queue.json')[:4]:
  root=O/'jobs'/j['id']
  if not (root/'failed.json').exists() or (root/'done.json').exists():continue
  e=read(root/'failed.json')['error']
  assert 'shared.py' in e and 'AssertionError' in e,e
  assert (root/'started').exists()
  save(root/'done.json',dict(result=launch(j,root,[]),finished=stamp(),revalidated=True))
if __name__=='__main__':recover()
