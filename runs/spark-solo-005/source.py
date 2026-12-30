import difflib, hashlib, json, subprocess, tempfile
from pathlib import Path

up=Path('runs/spark-code-001/upstream')
base=Path('domains/spark/patches/solo-expert-prefetch-first')
meta=json.loads((base/'proposal.json').read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
def patch(old,new):
    return ''.join(''.join(difflib.unified_diff(old[n].splitlines(True),new[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(new)).encode()
def sources():
    orig={n:(up/n).read_text() for n in meta['source_files']}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for n,s in orig.items():
            f=root/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(s)
        raw=(base/'candidate.patch').read_bytes()
        assert sha(raw)==meta['patch_sha256']
        subprocess.run(['git','apply','-'],input=raw,cwd=root,check=True)
        parent={n:(root/n).read_text() for n in orig}
    assert sha(patch(orig,parent))==meta['patch_sha256']
    return orig,parent
def replace(src,n,old,new):
    assert src[n].count(old)==1,(n,old)
    src[n]=src[n].replace(old,new)
