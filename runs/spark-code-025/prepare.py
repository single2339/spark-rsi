import hashlib,difflib,json
from pathlib import Path
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
prev=Path('runs/spark-code-024')
up=Path('runs/spark-code-001/upstream')
base=Path('domains/spark/patches/grouped-gather-adaptive-draft')
proposal=prev/'reviewed-proposal'
compose_patch(base,proposal,up,r/'expert')
f='zig/src/families/dsv41/model.zig'
source=(prev/'parent-src'/f).read_text()
anchor='            if (rows >= exl3_experts.exact_rows) {\n                const ws: exl3_experts.RoutedRows'
replacement="""            if (rows >= exl3_experts.exact_rows) {
                // Keep each FP32 partial in the packed output until its NCCL gather.
                var offset: usize = 0;
                for (routed[0..inputs.len]) |*group| {
                    group.out = m.ch.pm + offset * c.hidden * @sizeOf(f32);
                    offset += group.rows;
                }
                const ws: exl3_experts.RoutedRows"""
assert source.count(anchor)==1
changed=source.replace(anchor,replacement)
anchor="""                for (states) |*state| {
                    const ch = &state.ch;
                    try prompt.gather(e, ch, ch.pm, ch.gm);"""
assert changed.count(anchor)==1
changed=changed.replace(anchor,"""                for (states, routed[0..inputs.len]) |*state, group| {
                    const ch = &state.ch;
                    try prompt.gather(e, ch, group.out, ch.gm);""")
o=r/'caller';o.mkdir()
(o/'candidate.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),changed.splitlines(True),'a/'+f,'b/'+f)))
write_json(o/'proposal.json',dict(file=f,source_sha256=hashlib.sha256(source.encode()).hexdigest(),phase='direct-expert-output',hypothesis=json.loads((proposal/'proposal.json').read_text())['hypothesis']))
compose_patch(r/'expert',o,up,r/'service')
