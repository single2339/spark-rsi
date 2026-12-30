from pathlib import Path
import difflib,hashlib,json
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json

r=Path(__file__).parent
f='zig/src/families/dsv41/model.zig'
s=(r/'parent-src'/f).read_text()
p=json.loads((r/'proposal.json').read_text())
assert p['assignments']==['ch.pa = ch.pm;','ch.ga = ch.gm;']
def once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
start=s.index('    pub fn fillGroup('); stop=s.index('    /// The prompt',start)
body=s[start:stop]
old='            ch.gm = try arena.take(n * e.world * c.hidden * 4);'
body=once(body,old,old+'\n            // Each request reuses these private FP32 buffers between attention and MoE.\n'+'\n'.join('            '+line for line in p['assignments']))
loop='for (inputs, states, 0..) |input, *state, j| {'
body=once(body,loop,'for (inputs, states) |input, *state| {')
a=body.index('                try prompt.attention(');b=body.index('                try prompt.routeMoe',a)
edit=p['attention_boundary']
# The model also placed the assignments after the first write. Assign once at allocation.
edit=once(edit,'                ch.pa = ch.pm;\n                ch.ga = ch.gm;\n','')
edit=once(edit,loop,'for (states, 0..) |*state, j| {')
assert edit.count('prompt.attention(')==1 and edit.count('prompt.gather(')==1 and edit.count('prompt.ffnMixes(')==1
assert edit.splitlines()[0]==body[a:].splitlines()[0]
body=body[:a]+edit+'\n'+body[b:]
assert body.count('ncclGroupStart()')==2 and body.count('ncclGroupEnd()')==4
changed=s[:start]+body+s[stop:]
out=r/'edit';out.mkdir()
(out/'candidate.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),changed.splitlines(True),'a/'+f,'b/'+f)))
write_json(out/'proposal.json',dict(file=f,source_sha256=hashlib.sha256(s.encode()).hexdigest(),phase='grouped-attention-gather',hypothesis=p['hypothesis']))
compose_patch(Path('domains/spark/patches/grouped-gather-adaptive-draft'),out,Path('runs/spark-code-001/upstream'),r/'service')
