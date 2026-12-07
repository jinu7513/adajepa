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
