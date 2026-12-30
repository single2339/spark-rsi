"""Compose previously measured prefill and decode edits sharing the same reviewed parent."""
from pathlib import Path
import difflib,hashlib,json,subprocess,tempfile
here=Path(__file__).parent
u=Path('runs/spark-code-001/upstream')
base=Path('domains/spark/patches/grouped-prefill-coalesce')
gate=Path('runs/spark-code-013/service')
draft=Path('runs/spark-code-011/service')
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def bundle(p):
    m=read(p/'proposal.json'); b=(p/'candidate.patch').read_bytes()
    assert sha(b)==m['patch_sha256']
    return m,b
bm,bp=bundle(base);gm,gp=bundle(gate);dm,dp=bundle(draft)
tr_gate=read(Path('runs/spark-code-013/api/train/decision.json'))
tr_draft=read(Path('runs/spark-code-011/api/train/decision.json'))
layers=read(Path('runs/spark-code-013/measure/summary.json'))
assert layers['selected']==16 and tr_draft['mean_gain']>0
assert tr_draft['speculative_totals_by_request']['candidate']['rounds']<tr_draft['speculative_totals_by_request']['baseline']['rounds']
assert tr_gate['speculative_totals_by_request']['candidate']==tr_gate['speculative_totals_by_request']['baseline']
hashes={}
for m in (bm,gm,dm):
    for f,d in m['source_files'].items():
        assert sha((u/f).read_bytes())==d and hashes.setdefault(f,d)==d
def apply(tree,b):
    subprocess.run(['/usr/bin/git','apply','-'],cwd=tree,input=b,check=True)
def snapshot(root,patch):
    for f in hashes:
        p=root/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((u/f).read_bytes())
    apply(root,patch)
    return {f:(root/f).read_bytes() for f in hashes}
def diff(a,b):
    return b''.join(v for f in sorted(a) for v in difflib.diff_bytes(difflib.unified_diff,a[f].splitlines(True),b[f].splitlines(True),fromfile=('a/'+f).encode(),tofile=('b/'+f).encode()))
with tempfile.TemporaryDirectory() as t:
    p=Path(t);orig={f:(u/f).read_bytes() for f in hashes}
    back=snapshot(p/'parent',bp);prefill=snapshot(p/'gpu',gp);decode=snapshot(p/'joint',dp)
    inc=diff(back,prefill)
    assert {f for f in hashes if back[f]!=prefill[f]}=={'zig/kernels/cuda/experts_prefill.cu','zig/src/families/dsv41/exl3_experts.zig'}
    apply(p/'joint',inc)
    both={f:(p/'joint'/f).read_bytes() for f in hashes}
    apply(p/'gpu',diff(back,decode))
    assert all((p/'gpu'/f).read_bytes()==both[f] for f in hashes)
    final=diff(orig,both)
s=here/'service';s.mkdir(exist_ok=True)
(s/'candidate.patch').write_bytes(final)
(s/'proposal.json').write_text(json.dumps(dict(target='short-prefill-wide-decode',hypothesis='Combine a measured short gate/up tile in prefill with fewer target verification rounds in decode.',source_files={f:hashes[f] for f in hashes if orig[f]!=both[f]},patch_sha256=sha(final),common_parent=sha(bp),parents=[sha(gp),sha(dp)],verify_grouped_prefill=True),indent=2)+'\n')
