"""Dry-run by default. Rebase path strings in a disposable metadata working copy.

Never modifies checkpoints. Creates a .before_rebase copy for every changed file.
Does not update code hashes or authorize resuming a mismatched registered protocol.
"""
import argparse,json,shutil,re
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mapping',type=Path,required=True);p.add_argument('--apply',action='store_true')
    a=p.parse_args();mapping=json.loads(a.mapping.read_text())
    assert isinstance(mapping,dict) and all(isinstance(k,str) and isinstance(v,str) and k.startswith('/') and v.startswith('/') for k,v in mapping.items())
    prefixes=sorted(mapping,key=len,reverse=True)
    pattern=re.compile(r'(?<![\w/])(?:'+ '|'.join(re.escape(x) for x in prefixes)+r')(?=/|[\"\'\s]|$)') if prefixes else None
    changes=[]
    for f in sorted(a.root.rglob('*')):
        if f.is_symlink() or f.suffix not in ['.json','.yaml','.yml'] or not f.is_file():continue
        original=f.read_text();updated=original
        if pattern:updated=pattern.sub(lambda match: mapping[match.group(0)],original)
        if updated==original:continue
        if f.suffix=='.json':json.loads(updated)
        backup=f.with_name(f.name+'.before_rebase')
        if a.apply:
            if backup.exists():raise RuntimeError(f'Existing rebase backup; inspect before repeating: {backup}')
            shutil.copy2(f,backup);f.write_text(updated)
        changes.append(str(f))
    print(json.dumps(dict(applied=a.apply,files=changes,note='Original archives and code-hash registrations are unchanged. Review source compatibility separately.'),indent=2))
if __name__=='__main__':main()
