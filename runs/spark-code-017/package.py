from pathlib import Path
import json,hashlib,difflib,subprocess
from spark_rsi.engine_code import compose_patch
r=Path(__file__).parent;parent=Path('domains/spark/patches/grouped-prefill-coalesce');base=Path('runs/spark-code-001/upstream');f='zig/src/families/dsv41/prompt.zig'
v=json.loads((r/'proposal.json').read_text());m=json.loads((parent/'proposal.json').read_text());src=r/'parent-source'
for name,h in m['source_files'].items():
 b=(base/name).read_bytes();assert hashlib.sha256(b).hexdigest()==h
 p=src/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
subprocess.run(['/usr/bin/git','apply','-'],input=(parent/'candidate.patch').read_bytes(),cwd=src,check=True)
p=src/f;s=p.read_text()
point='    var col: usize = 0;\n    if (n > 128) {'
assert s.count(point)==1
body='''    if (e.world == 2 and e.two == null and c.hidden == 5120 and n > 128 and n <= 512 and groups <= 4) {
        const stripe: usize = ROWS;
        var row: usize = 0;
        while (row < n) : (row += stripe) {
            const count = @min(stripe, n - row);
            var xs: [4]u64 = undefined;
            var outputs: [4]u64 = undefined;
            var offset: usize = 0;
            for (lay.wo_a[0..groups], 0..) |wo, g| {
                xs[g] = ch.o + (row * hl * hd + g * gk) * 2;
                outputs[g] = ch.u + (row * uw + offset) * 2;
                offset += wo.n;
            }
            const ldx: [4]usize = @splat(hl * hd);
            const ldy: [4]usize = @splat(uw);
            const dtype: [4]exl3_linear.DType = @splat(.bf16);
            try grouped(e, ch, count, lay.wo_a[0..groups], xs[0..groups], ldx[0..groups], outputs[0..groups], ldy[0..groups], dtype[0..groups]);
ROW_B        }
FULL_B        return;
    }
'''.replace('ROWS',str(v['slice_rows'])).replace('ROW_B','            try mmRows(e, ch, count, lay.wo_b, ch.u + row * uw * 2, uw, ch.pa + row * c.hidden * 4, .fp32, c.hidden);\n' if v['scope']=='both' else '').replace('FULL_B','    '+'    try mm(e, ch, lay.wo_b, ch.u, uw, ch.pa, .fp32, c.hidden);\n' if v['scope']=='wo_a' else '')
def diff(a,b):
 return ''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+f,tofile='b/'+f))
edit=r/'edit';edit.mkdir(exist_ok=True)
(edit/'candidate.patch').write_text(diff(s,s.replace(point,body+point)))
(edit/'proposal.json').write_text(json.dumps(dict(phase='prefill-output-projection',hypothesis=v['hypothesis'],file=f,source_sha256=hashlib.sha256(s.encode()).hexdigest())))
compose_patch(parent,edit,base,r/'service')
(r/'branch.zig').write_text(body)
