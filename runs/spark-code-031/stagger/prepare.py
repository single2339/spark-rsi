from pathlib import Path
import json, difflib,subprocess,tempfile
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
names=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files']
with tempfile.TemporaryDirectory() as d:
    base=Path(d)
    for n in names:
        p=base/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=base,input=(r.parent/'clock/trace.patch').read_bytes(),check=True)
    n='zig/src/families/dsv41/lanes_main.zig';p=base/n;s=p.read_text()
    def edit(old,new):
        global s
        assert s.count(old)==1
        s=s.replace(old,new)
    edit('            cfg.k.draft_slack=arms[admitted/4];','            cfg.k.draft_slack=arms[(admitted/4)%arms.len];')
    edit('        while (idle and admitted < reqs.len and admitted-first < 4 and core.activeCount() + admitted-first < par) {', '''        const batch=finished/4;
        const first_count:usize=if ((batch/10)%2==0) 3 else 2;
        const limit:usize=if (idle and admitted%4==0) first_count else if (admitted%4!=0) 4-admitted%4 else 0;
        while (admitted < reqs.len and admitted-first < limit and core.activeCount() + admitted-first < par) {'''.replace('const batch=finished/4','const burst_index=finished/4').replace('(batch/10)','(burst_index/10)'))
    # The first subgroup executes one target wave before admitting the remainder, including
    # the case where a short subgroup finishes in that wave. Reset only at real group boundaries.
    edit('const idle = admitted == finished;', 'const idle = admitted == finished and admitted%4==0;')
    p.write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(base/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
