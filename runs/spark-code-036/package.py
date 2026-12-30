"""Build the real grouped first-token path on the current recommended source."""
import difflib,hashlib,json,subprocess,tempfile
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
up=Path('runs/spark-code-001/upstream');pkg=Path('domains/spark/patches/grouped-greedy-prompt-head');meta=read(pkg/'proposal.json')
raw={n:(up/n).read_text() for n in meta['source_files']}
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n,s in raw.items():
        p=root/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=root,input=(pkg/'candidate.patch').read_bytes(),check=True)
    parent={n:(root/n).read_text() for n in raw}
src=parent.copy()
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
fam='zig/src/families/dsv41/'
f=fam+'prompt.zig';s=src[f];a=s.index('pub fn attention(');b=s.index('    const lay =',a)
sig=s[a:b];j=s.index('\n}',b);end=s.index('    // wo_a:',b)
body=s[b:end];out=s[end:j]
# Native callers retain the original attention entry point and its 2D branch.
wrapper=sig+'''    try attentionRows(e,ch,cs,sh,li,ring,floor,kv_done);
    try outputRows(e,ch,li,ch.n);
}

'''+sig.replace('pub fn attention(','pub fn attentionRows(')+body+'}\n\n'+'''pub fn outputRows(e: *const Engine,ch: *Chunk,li: usize,n: usize) !void {
    const lay=e.w.layers[li];
    const c=e.c;
    const hl=e.heads();
    const hd=c.head_dim;
'''+out.replace('try mm(e, ch, wo,','try mmRows(e, ch, n, wo,').replace('try mm(e, ch, lay.wo_b,','try mmRows(e, ch, n, lay.wo_b,')
src[f]=s[:a]+wrapper+s[j:]
f=fam+'model.zig';s=src[f];a=s.index('    pub fn fillGroup(');b=s.index('\n    }',a);block=s[a:b]
anchor='        for (0..c.layers) |li| {'
block=edit(block,anchor,'''        const attention_width=e.heads()*c.head_dim;
        const out_rows=try arena.take(total*attention_width*2);
        const partial=try arena.take(total*c.hidden*4);
'''+anchor)
anchor='            for (inputs, states, 0..) |input, *state, j| {'
block=edit(block,anchor,'            for (inputs, states) |input, *state| {')
line=next(l for l in block.splitlines() if 'try prompt.attention(e,' in l)
block=edit(block,line,'''                ch.o=out_rows+rows*attention_width*2;
                ch.pa=partial+rows*c.hidden*4;
'''+line.replace('try prompt.attention(', 'try prompt.attentionRows(')+'''
                rows+=ch.n;
            }
            var group=m.ch;
            group.o=out_rows;
            group.pa=partial;
            try prompt.outputRows(e,&group,li,rows);
            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))
                std.debug.print("rsi grouped output projections\\n",.{});
            for (states,0..) |*state,j| {
                const ch=&state.ch;''')
block=edit(block,'                rows += ch.n;','')
src[f]=s[:a]+block+s[b:]
out=r/'service';out.mkdir(exist_ok=True)
inc=diff(parent,src);patch=diff(raw,src)
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
sha=lambda x:hashlib.sha256(x).hexdigest()
write_json(out/'proposal.json',{**meta,'target':'grouped-attention-output-projections','hypothesis':read(r/'output-proposal.json')['change'],'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch),'child_sha256':sha(inc)})
