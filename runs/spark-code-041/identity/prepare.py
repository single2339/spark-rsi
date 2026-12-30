import difflib,json
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
p=Path('runs/spark-code-038/parent-source')
files=set(json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())['source_files'])
pre='zig/src/families/dsv41/'
m,rd,pr=[pre+n+'.zig' for n in ['model','round','prompt']]
files.add(rd)
s={n:((p/n) if (p/n).exists() else up/n).read_text() for n in files}
def edit(n,a,b):
    assert s[n].count(a)==1,(n,a)
    s[n]=s[n].replace(a,b)
edit(pr,'pub fn routeMoe(', (r/'probe.zig').read_text()+'\npub fn routeMoe(')
edit(m,'                try prompt.routeMoe(e, ch, li);','                try prompt.routeMoe(e, ch, li);\n                try prompt.recordExpertRows(e,li,0,ch.x,ch.pick,ch.n);')
line=next(x for x in s[m].splitlines() if x.startswith('    pub fn fillGroup('))
edit(m,line,line+'\n        std.debug.print("{{\\"rsi_moe_batch\\":{d}}}\\n",.{inputs.len});')
key='    try rd.mark(e, .m_rt);'
edit(rd,key,key+'\n    try prompt.recordExpertRows(e,li,1,rd.x,rd.pick,R);')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),s[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(files)))
