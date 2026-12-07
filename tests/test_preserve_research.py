import importlib.util,json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('backup',Path(__file__).parents[1]/'scripts/preserve_research.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_deduplicated_roundtrip_and_incremental(tmp_path,monkeypatch):
 home=tmp_path/'home';home.mkdir();src=home/'study';src.mkdir();(src/'one.txt').write_text('same');(src/'two.txt').write_text('same');(src/'.env').write_text('never copy')
 monkeypatch.setattr(m,'HOME',home);monkeypatch.setattr(m,'DEST',tmp_path/'backup');monkeypatch.setattr(m,'ROOTS',['study'])
 m.snapshot();manifest=m.read(m.DEST/'latest_manifest.json',{})
 assert len(manifest['files'])==2 and len(manifest['catalog'])==1
 restored=tmp_path/'restored';m.restore(m.DEST/'latest_manifest.json',m.DEST/'packs',restored)
 assert (restored/'study/one.txt').read_text()=='same';assert not (restored/'study/.env').exists()
 (src/'one.txt').write_text('changed');m.snapshot();new=m.read(m.DEST/'latest_manifest.json',{})
 assert len(new['catalog'])==2
 with pytest.raises(AssertionError):m.restore(m.DEST/'latest_manifest.json',m.DEST/'packs',restored)

def test_restore_rejects_parent_traversal(tmp_path):
 import hashlib,tarfile,io
 h=hashlib.sha256(b'x').hexdigest()
 with tarfile.open(tmp_path/'pack.tar','w') as t:
  info=tarfile.TarInfo('objects/'+h);info.size=1;t.addfile(info,io.BytesIO(b'x'))
 manifest=tmp_path/'m.json';manifest.write_text(json.dumps({'files':[{'path':'../escape','sha256':h}],'catalog':{h:{'pack':'pack.tar'}}}))
 with pytest.raises(AssertionError):m.restore(manifest,tmp_path,tmp_path/'out')
 assert not (tmp_path/'escape').exists()

def test_uploaded_manifest_cannot_certify_missing_pack(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'DEST',tmp_path);(tmp_path/'packs').mkdir();(tmp_path/'manifests').mkdir()
 manifest=tmp_path/'manifests/manifest-test.json'
 manifest.write_text(json.dumps({'files':[{'sha256':'missing'}],'catalog':{'missing':{'pack':'not-yet-uploaded.tar'}}}))
 assets=[]
 def fake_gh(*args):
  if args[:2]==('release','upload'):
   p=Path(args[3]);assets.append(dict(name=p.name,id=1,size=p.stat().st_size,state='uploaded',digest='sha256:'+m.sha(p),browser_download_url='https://example.invalid/'+p.name));return ''
  if args[0]=='api':return json.dumps({'assets':assets})
  if args[:2]==('release','edit'):raise AssertionError('Must not publish completeness')
  return ''
 monkeypatch.setattr(m,'gh',fake_gh)
 assert not m._sync()
 assert m.read(tmp_path/'upload_status.json',{})['state']=='partial_assets_verified'
