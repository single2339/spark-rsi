import difflib,hashlib,subprocess,tempfile
from pathlib import Path
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
f='zig/src/families/dsv41/model.zig'
with tempfile.TemporaryDirectory() as root:
    dest=Path(root)/f;dest.parent.mkdir(parents=True);dest.write_bytes((r.parent/'parent-src'/f).read_bytes())
    subprocess.run(['/usr/bin/git','apply','-'],cwd=root,input=(r.parent/'clock/edit/candidate.patch').read_bytes(),check=True)
    src=dest.read_text()
sig='    pub fn fillGroup(m: *Model, inputs: []const FillInput, logits: ?[]f32) !void {'
wrapper="""    pub fn fillGroup(m: *Model, inputs: []const FillInput, logits: ?[]f32) !void {
        try m.clockFillGroup(inputs, logits, 0);
        const saved = if (logits) |out| try m.gpa.dupe(u8, std.mem.sliceAsBytes(out)) else null;
        defer if (saved) |copy| m.gpa.free(copy);
        for (1..3) |rep| {
            try m.clockFillGroup(inputs, logits, rep);
            if (saved) |copy| if (!std.mem.eql(u8, copy, std.mem.sliceAsBytes(logits.?))) return error.WarmReplayLogitsChanged;
        }
        std.debug.print("{{\\"warm_logits_words\\":{d},\\"warm_repetitions\\":2}}\\n", .{if (logits) |out| out.len else @as(usize,0)});
    }

    fn clockFillGroup(m: *Model, inputs: []const FillInput, logits: ?[]f32, warm_rep: usize) !void {"""
assert src.count(sig)==1
changed=src.replace(sig,wrapper)
needle='prefill_clock_rows'; pos=changed.index(needle)
b=changed.rindex('std.debug.print(',0,pos);e=changed.index('\n',pos)
line=changed[b:e]
changed=changed[:b]+line.replace('prefill_clock_rows','warm_rep\\":{d},\\"prefill_clock_rows').replace('.{total,','. {warm_rep,total,'.replace('. {','.{'))+changed[e:]
o=r/'edit';o.mkdir()
(o/'candidate.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),changed.splitlines(True),'a/'+f,'b/'+f)))
write_json(o/'proposal.json',dict(phase='warm-exclusive-prefill-clock',file=f,source_sha256=hashlib.sha256(src.encode()).hexdigest(),hypothesis='Distinguish first-use overhead from steady-state prefill and check every head logit across three passes.'))
compose_patch(r.parent/'clock/service',o,Path('runs/spark-code-001/upstream'),r/'service')
