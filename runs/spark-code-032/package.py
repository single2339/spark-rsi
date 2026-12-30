"""Promote only a positive training arm to a selectable candidate; retain the best rejected arm for a diagnostic A/B."""
import difflib,hashlib,json,subprocess,tempfile
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
up=Path('runs/spark-code-001/upstream');pkg=Path('domains/spark/patches/grouped-gather-adaptive-draft');meta=read(pkg/'proposal.json')
sel=read(r/'shared/selection.json')
arm=max(('1','2'),key=lambda k:sel['training'][k]['mean_gain'])
assert sel['selected'] in (0,int(arm))
rd='zig/src/families/dsv41/round.zig'
meta['source_files'][rd]=hashlib.sha256((up/rd).read_bytes()).hexdigest()
raw={n:(up/n).read_text() for n in meta['source_files']}
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n,s in raw.items():
        p=root/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=root,input=(pkg/'candidate.patch').read_bytes(),check=True)
    parent={n:(root/n).read_text() for n in raw}
src=parent.copy()
a=(r/'shared/arm0.zig').read_text().strip()
b=(r/('shared/arm'+arm+'.zig')).read_text().strip()
assert src[rd].count(a)==1 and a!=b
# Only change the measured two-rank layout. Other layouts keep their native schedule.
marker='    const Notice = struct { var seen=std.atomic.Value(bool).init(false); };'
notice='        if (rd.pf != null and !Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic)) std.debug.print("rsi shared prefetch arm='+arm+'\\n", .{});'
src[rd]=src[rd].replace(a,marker.lstrip()+'\n    if (e.world == 2 and e.two == null and c.hidden == 5120) {\n'+notice+'\n        '+b+'\n    } else {\n        '+a+'\n    }')
out=r/'service';out.mkdir(exist_ok=True)
inc=diff(parent,src);patch=diff(raw,src)
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
sha=lambda b:hashlib.sha256(b).hexdigest()
field='priority' if arm=='1' else 'capacity'
write_json(out/'proposal.json',{**meta,'target':'shared-weight-prefetch-'+field,'hypothesis':read(r/'shared/proposal.json')[field],'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch),'child_sha256':sha(inc)})
write_json(r/'service-choice.json',dict(arm=int(arm),eligible=sel['selected']!=0,reason='Best frozen modified training arm. A failed native screen is benchmarked as diagnostic only.'))
