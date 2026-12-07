"""Content-addressed, incremental research backup; no training or GPU work.

Bulk assets go to GitHub Releases, never Git history. Requires gh authentication.
"""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,tarfile,tempfile,time,zipfile
from pathlib import Path
HOME=Path('/home/jinwoo')
DEST=HOME/'adajepa-preservation-20261206'
REPO='jinu7513/adajepa';TAG='paper-b-preservation-2026-12-06'
MAX_PACK=1500*1024**2
ROOTS=['adajepa-two-track','adajepa-point-maze','adajepa-visual-robustness','adajepa-paper-b','adajepa-experiments/checkpoints','adajepa-experiments/runs','adajepa-experiments/reports','adajepa-experiments/data','adajepa-experiments/implementation-checks','.cache/torch/hub/checkpoints','.cache/torch/hub/facebookresearch_dinov2_b48308a']
SKIP={'.git','.cache','.pytest_cache','__pycache__','wandb','node_modules','.venv','venv','data_full','data_downloads','downloads','.ssh','.codex'}
SECRET={'.env','.netrc','.git-credentials','credentials.json','hosts.yml'}

def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def read(p,default):return json.loads(p.read_text()) if p.exists() else default
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def files():
 seen=set()
 for root in ROOTS:
  for directory,dirs,names in os.walk(HOME/root,followlinks=False):
   dirs[:]=sorted(d for d in dirs if d not in SKIP)
   for n in sorted(names):
    p=Path(directory)/n
    if n in SECRET or n.endswith(('.lock','.tmp','.pyc','.sock')) or n.startswith('.env.'):continue
    if not p.is_file() or p in seen:continue
    seen.add(p);yield p

def snapshot(include_latest=False):
 DEST.mkdir(exist_ok=True);(DEST/'packs').mkdir(exist_ok=True);(DEST/'manifests').mkdir(exist_ok=True)
 stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+f'-{time.time_ns()%1000000000:09d}'
 prior=read(DEST/'latest_manifest.json',{});old={x['path']:x for x in prior.get('files',[])}
 catalog=read(DEST/'catalog.json',{});records=[];skipped=[];pack=None;packpath=None;packbytes=0;seq=0;added=[]
 def close_pack():
  nonlocal pack,packpath
  if pack is None:return
  pack.close();s=sha(packpath);final=DEST/'packs'/f'{stamp}-{packpath.stem}-{s[:12]}.tar';packpath.rename(final)
  for h in added:catalog[h]['pack']=final.name
  added.clear();save(DEST/'catalog.json',catalog);pack=None;packpath=None
 try:
  for i,p in enumerate(files()):
   if shutil.disk_usage(DEST).free<50*1024**3:raise RuntimeError('Keep50GiB free for active research')
   rel=str(p.relative_to(HOME));before=p.stat();signature=[before.st_size,before.st_mtime_ns,before.st_ino]
   previous=old.get(rel)
   if previous and (previous.get('source_signature')==signature or ('latest' in p.name and not include_latest)):
    records.append(previous);continue
   try:
    with tempfile.NamedTemporaryFile(dir=DEST,delete=False,prefix='copy-',suffix='.tmp') as out:
     tmp=Path(out.name);h=hashlib.sha256()
     with p.open('rb') as src:
      opened=os.fstat(src.fileno())
      for b in iter(lambda:src.read(8*1024**2),b''):out.write(b);h.update(b)
      after_fd=os.fstat(src.fileno())
    after=p.stat()
    if (opened.st_size,opened.st_mtime_ns,opened.st_ino)!=(after_fd.st_size,after_fd.st_mtime_ns,after_fd.st_ino) or signature!=[after.st_size,after.st_mtime_ns,after.st_ino]:
     skipped.append(dict(path=rel,reason='changed_during_copy'));tmp.unlink();continue
    if tmp.stat().st_size!=before.st_size:raise RuntimeError('size mismatch')
    if p.suffix in ('.pt','.pth','.ckpt') and 'latest' in p.name:
     if not zipfile.is_zipfile(tmp):raise RuntimeError('mutable checkpoint is not a validated torch ZIP')
     with zipfile.ZipFile(tmp) as z:
      if z.testzip() is not None:raise RuntimeError('checkpoint CRC failure')
    digest=h.hexdigest()
    if digest not in catalog:
     estimate=before.st_size+2048
     if pack is not None and packbytes+estimate>MAX_PACK:close_pack()
     if before.st_size>=MAX_PACK:raise RuntimeError('single file exceeds pack cap: '+rel)
     if pack is None:
      seq+=1;packpath=DEST/f'part{seq:04d}.partial';pack=tarfile.open(packpath,'w');packbytes=0
     ti=tarfile.TarInfo('objects/'+digest);ti.size=before.st_size;ti.mode=0o600
     with tmp.open('rb') as f:pack.addfile(ti,f)
     catalog[digest]=dict(size=before.st_size,pack=None);added.append(digest);packbytes+=estimate
    tmp.unlink()
    records.append(dict(path=rel,sha256=digest,size=before.st_size,mode=before.st_mode&0o777,source_signature=signature,source_mtime=before.st_mtime,snapshot_utc=stamp,mutable_latest='latest' in p.name,original_symlink=os.readlink(p) if p.is_symlink() else None))
   except Exception as e:
    if 'tmp' in locals() and tmp.exists():tmp.unlink()
    skipped.append(dict(path=rel,reason=str(e)))
   if i%100==0:save(DEST/'progress.json',dict(stage='snapshot',files=len(records),skipped=len(skipped),path=rel))
 finally:close_pack()
 # Do not lose the last valid version of a concurrently rewritten artifact.
 seen={x['path'] for x in records}
 for x in skipped:
  if x['path'] in old and x['path'] not in seen:records.append(old[x['path']]);seen.add(x['path'])
 manifest=dict(version=1,created_utc=stamp,source_base=str(HOME),roots=ROOTS,excluded_raw_data=True,files=records,skipped=skipped,catalog=catalog,remote_verified=False)
 dest=DEST/'manifests'/f'manifest-{stamp}.json';save(dest,manifest);save(DEST/'latest_manifest.json',manifest)
 summary=dict(state='local_snapshot_ready',manifest=dest.name,files=len(records),logical_bytes=sum(x['size'] for x in records),unique_bytes=sum(x['size'] for x in catalog.values()),packs=len(list((DEST/'packs').glob('*.tar'))),skipped=skipped,remote_verified=False)
 save(DEST/'status.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='skipped'}),flush=True)

def gh(*args):return subprocess.check_output(['gh',*args],text=True,stderr=subprocess.PIPE)
def _sync():
 # Authentication is supplied by gh; never log or persist tokens.
 try:gh('auth','status')
 except subprocess.CalledProcessError:
  save(DEST/'upload_status.json',dict(state='blocked_authentication',uploaded=False));return False
 try:gh('release','view',TAG,'--repo',REPO)
 except subprocess.CalledProcessError:
  gh('release','create',TAG,'--repo',REPO,'--target','research/paper-b-predictor-compatible','--title','Paper B research preservation — December 6, 2026','--notes','Checkpoints, derived caches, results and runtime source snapshots. See repository preservation report and manifests. Raw training datasets and credentials are excluded. Assets are immutable; verify SHA256 before restoration.')
 data=json.loads(gh('api',f'repos/{REPO}/releases/tags/{TAG}'));existing={x['name']:x for x in data['assets']};verified=read(DEST/'upload_verification.json',{})
 ordered=sorted((DEST/'packs').glob('*.tar'))+sorted((DEST/'manifests').glob('*.json'))
 import concurrent.futures,threading
 guard=threading.Lock();errors=[]
 def upload_one(p):
  expected=sha(p);meta=existing.get(p.name)
  if not meta:
   gh('release','upload',TAG,str(p),'--repo',REPO)
   data=json.loads(gh('api',f'repos/{REPO}/releases/tags/{TAG}'));meta=next(x for x in data['assets'] if x['name']==p.name)
  assert meta['size']==p.stat().st_size and meta['state']=='uploaded','remote asset incomplete'
  if meta.get('digest')=='sha256:'+expected:method='GitHub asset digest'
  elif verified.get(p.name,{}).get('sha256')==expected and verified[p.name].get('asset_id')==meta['id']:return
  else:
   with tempfile.TemporaryDirectory(dir=DEST) as td:
    gh('release','download',TAG,'--repo',REPO,'--pattern',p.name,'--dir',td)
    assert sha(Path(td)/p.name)==expected
   method='downloaded SHA256'
  with guard:
   verified[p.name]=dict(asset_id=meta['id'],sha256=expected,bytes=meta['size'],url=meta['browser_download_url'],method=method,verified_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
   save(DEST/'upload_verification.json',verified)
   save(DEST/'upload_status.json',dict(state='uploading',verified_assets=len(verified),batch_assets=len(ordered),parallel_uploads=3))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  tasks={pool.submit(upload_one,p):p for p in ordered}
  for f in concurrent.futures.as_completed(tasks):
   try:f.result()
   except Exception as e:errors.append(dict(asset=tasks[f].name,error=type(e).__name__))
  captured_manifests=[p for p in ordered if p.parent.name=='manifests']
 latest=captured_manifests[-1] if captured_manifests else None
 required=set()
 if latest:
  manifest=read(latest,{})
  required={manifest['catalog'][f['sha256']]['pack'] for f in manifest['files']}|{latest.name}
 complete=latest is not None and required.issubset(verified)
 status=dict(state='verified' if complete else 'partial_assets_verified',assets=len(ordered),errors=errors,release=f'https://github.com/{REPO}/releases/tag/{TAG}',manifest=latest.name if latest else None,verified_bytes=sum(x['bytes'] for x in verified.values()))
 save(DEST/'upload_status.json',status)
 if complete:
  notes=DEST/'release_notes.md'
  notes.write_text('# Paper B research preservation\n\nLatest fully verified snapshot: `'+latest.name+'`.\n\nAll '+str(len(required)-1)+' required tar packs and this manifest have passed remote size/SHA256 verification. Restore only with a complete manifest and its referenced packs.\n\n'+str(len(manifest['files']))+' source paths; checkpoints, derived caches, results and runtime source. Raw training data and credentials are excluded. This is a per-file snapshot, not a globally paused training image.\n\nNew snapshots continue during the authorized four-day preservation window. See [recovery instructions](https://github.com/'+REPO+'/blob/research/paper-b-predictor-compatible/docs/research/preservation_2026-12-06/RESTORE.md). Scientific experiment status is separate.\n')
  gh('release','edit',TAG,'--repo',REPO,'--notes-file',str(notes))
  # Only this machine-owned status file is updated; never rewrite research prose.
  published=read(DEST/'published_status.json',{})
  if published.get('manifest')!=latest.name:
   import base64
   branch='research/paper-b-predictor-compatible';path='docs/research/preservation_2026-12-06/status.json'
   current=json.loads(gh('api',f'repos/{REPO}/contents/{path}?ref={branch}'))
   status.update(all_checkpoints_remote_verified=not any(Path(x['path']).suffix in ('.pt','.pth','.ckpt') for x in manifest['skipped']),all_manifest_objects_remote_verified=True,coverage='All files in the named manifest; excludes later writes and any skipped paths.',files=len(manifest['files']),skipped=manifest['skipped'],captured_at=manifest['created_utc'])
   payload=dict(message='Record verified research backup '+latest.name,branch=branch,sha=current['sha'],content=base64.b64encode((json.dumps(status,indent=2)+'\n').encode()).decode())
   request=DEST/'status_update_request.json';save(request,payload)
   gh('api',f'repos/{REPO}/contents/{path}','--method','PUT','--input',str(request))
   save(DEST/'published_status.json',dict(manifest=latest.name,time=time.time()))
 return complete

def sync():
 with (DEST/'.upload.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  return _sync()

def restore(manifest_path,packs,out):
 m=read(Path(manifest_path),{});out=Path(out);packs=Path(packs)
 wanted={x['sha256'] for x in m['files']};objects=out/'.backup_objects';objects.mkdir(parents=True,exist_ok=True)
 for name in sorted({m['catalog'][h]['pack'] for h in wanted}):
  with tarfile.open(packs/name,'r') as t:
   for member in t:
    h=member.name.removeprefix('objects/')
    if h not in wanted:continue
    assert member.isfile() and len(h)==64 and all(c in '0123456789abcdef' for c in h)
    target=objects/h
    with t.extractfile(member) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,8*1024**2)
    assert sha(target)==h
 for f in m['files']:
  rel=Path(f['path']);assert not rel.is_absolute() and '..' not in rel.parts
  target=out/rel;target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():assert sha(target)==f['sha256'];continue
  shutil.copyfile(objects/f['sha256'],target);target.chmod(f['mode'])
 print('Restored and verified',len(m['files']),'files. Original paths are relative to',m['source_base'])

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['snapshot','sync','watch','upload-watch','restore']);a.add_argument('--include-latest',action='store_true');a.add_argument('--hours',type=float,default=96);a.add_argument('--defer-initial-snapshot',action='store_true');a.add_argument('--manifest');a.add_argument('--packs');a.add_argument('--out');v=a.parse_args();DEST.mkdir(exist_ok=True)
 if v.mode=='restore':restore(v.manifest,v.packs,v.out)
 elif v.mode=='sync':sync()
 elif v.mode=='upload-watch':
  end=time.time()+v.hours*3600
  while time.time()<end:
   try:sync()
   except Exception as e:save(DEST/'upload_error.json',dict(error=type(e).__name__,time=time.time()))
   time.sleep(60)
 else:
  with (DEST/'.backup.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   if v.mode=='snapshot':snapshot(v.include_latest)
   elif v.mode=='sync':sync()
   else:
    end=time.time()+v.hours*3600;last_snapshot=time.time() if v.defer_initial_snapshot else 0;last_latest=last_snapshot
    save(DEST/'watcher.json',dict(state='running',pid=os.getpid(),deadline_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(end)),interval_seconds=18000))
    while time.time()<end:
     try:
      if time.time()-last_snapshot>=18000:
       latest=time.time()-last_latest>=12*3600;snapshot(latest);last_snapshot=time.time()
       if latest:last_latest=time.time()
      sync()
     except Exception as e:save(DEST/'watcher_error.json',dict(error=type(e).__name__,time=time.time()))
     time.sleep(300)
    snapshot(True);sync();save(DEST/'watcher.json',dict(state='finished',pid=os.getpid(),time=time.time()))
