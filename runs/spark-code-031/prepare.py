import difflib
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from spark_rsi.evolve import write_json

r = Path(__file__).parent
package = Path('domains/spark/patches/grouped-gather-adaptive-draft')
up = Path('runs/spark-code-001/upstream')
read = lambda p: json.loads(p.read_text())
sha = lambda data: hashlib.sha256(data).hexdigest()
work = read(r.with_name('spark-code-030')/'workloads.json')
work['validation'] = work['test']
work['test'] = [dict(id='r31-'+key, prompt=prompt, expected=answer, check='exact' if isinstance(answer,str) else 'json',max_tokens=128) for key,prompt,answer in [
    ('yield','Batch J produced 14 g from 20 g of feedstock. Batch K produced 18 g from 24 g. Return only a JSON array of the two percentage yields in order, as whole numbers.',[70,75]),
    ('seal','The experiment log reads: The inlet was opened. The seal remained intact. The hose was removed. Copy exactly the sentence about the seal, including punctuation.','The seal remained intact.'),
    ('arrival','Sensors X, Y and Z triggered at 12, 9 and 15 seconds, respectively. Return only a JSON array of their labels in chronological order.',['Y','X','Z']),
    ('mineral','Mineral notes: sample D contained quartz, sample E contained calcite, and sample F contained mica. Which mineral occurred in sample E? Return only the lowercase mineral name.','calcite')]]
write_json(r/'workloads.json',work)
proposal=read(r.with_name('spark-code-030')/'revised-next.json')
write_json(r/'protocol.json',dict(parent='023',proposal=proposal,change='DSv4.1 width-8 head only. In a shared wave offer up to one extra native draft beyond the previous grant plus two. Preserve the adaptive allocator, copy/forced paths, context bounds, and target budget. Check real draft depth and verification rounds on token-identical traces. Compare natural API completions on four alternating pairs against parent and audit frozen independent set against deployment.',minimum_paired_gain=0))
meta=read(package/'proposal.json')
config='zig/src/core/lanes/config.zig'
family='zig/src/families/dsv41/lanes.zig'
raw={n:(up/n).read_text() for n in [*meta['source_files'],config]}
meta['source_files'][config]=sha(raw[config].encode())
def patch(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True), b[n].splitlines(True), fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
def edit(text,mark,replacement):
    assert text.count(mark)==1,mark
    return text.replace(mark,replacement)
with TemporaryDirectory() as tmp:
    base=Path(tmp)
    for n,s in raw.items():
        p=base/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=base,input=(package/'candidate.patch').read_bytes(),check=True)
    parent={n:(base/n).read_text() for n in raw}
src=parent.copy()
src[config]=edit(src[config],'    draft_probabilities: bool = false,','    draft_slack: i64 = (Constants{}).draft_slack,\n    draft_probabilities: bool = false,')
src[config]=edit(src[config],'            .node_probabilities = m.draft_probabilities,','            .k = .{ .draft_slack = m.draft_slack },\n            .node_probabilities = m.draft_probabilities,')
src[family]=edit(src[family],'            .draft_probabilities = drafting,','            .draft_slack = if (width == window_rows) 3 else 2,\n            .draft_probabilities = drafting,')
out=r/'service';out.mkdir(exist_ok=True)
inc=patch(parent,src);full=patch(raw,src)
(out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
write_json(out/'proposal.json',{**meta,'target':'shared-draft-extra','hypothesis':proposal['mechanism'],'patch_sha256':sha(full),'child_sha256':sha(inc),'parent_sha256':meta['patch_sha256']})
# Apply the exact previous token diagnostics to our two modified source files.
with TemporaryDirectory() as tmp:
    base=Path(tmp)
    for n,s in raw.items():
        p=base/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=base,check=True,input=Path('runs/spark-code-029/trace/trace.patch').read_bytes())
    subprocess.run(['git','apply','-'],cwd=base,check=True,input=inc)
    (r/'trace/trace.patch').write_bytes(patch(raw,{n:(base/n).read_text() for n in raw}))
