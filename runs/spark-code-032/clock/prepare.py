import difflib,itertools,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
names=list(json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files'])
rd='zig/src/families/dsv41/round.zig';names.append(rd)
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
arms=[0,1,2]+[x for trip in itertools.permutations(range(3)) for x in trip]+[0]
(r/'order.json').write_text(json.dumps(arms)+'\n')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n in names:
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=root,input=Path('runs/spark-code-031/clock/trace.patch').read_bytes(),check=True)
    p=root/rd;s=p.read_text()
    marker='    fn prefetch(rd: *Round, e: *const Engine, ranges: []const [2]u64, budget: u64) !void {'
    s=edit(s,marker,marker+'''
        try rd.measuredPrefetch(e,ranges,budget,false);
    }
    fn measuredPrefetch(rd: *Round, e: *const Engine, ranges: []const [2]u64, budget: u64, next_layer:bool) !void {''')
    at='        if (a.n == 0) return;'
    s=edit(s,at,at+'''
        const idx=@intFromBool(next_layer);
        prefetch_calls[idx]+=1;
        offered[idx]+=budget-left;
        if (arm==2 or (arm==1 and next_layer)) return;
        issued[idx]+=budget-left;''')
    i=s.index('    // the prefetch behind the experts:');j=s.index('/// An EXL3 linear',i)
    part=s[i:j];assert part.count('rd.prefetch(')==3
    part=part.replace('rd.prefetch(','rd.measuredPrefetch(').replace('prefetch_budget / 4);','prefetch_budget / 4,true);').replace('prefetch_budget);','prefetch_budget,true);')
    s=s[:i]+part+s[j:]
    s+=r'''
var sequence:usize=0;
pub var arm:u32=0;
var offered=[_]u64{0,0};
var issued=[_]u64{0,0};
var prefetch_calls=[_]u64{0,0};
pub fn startTrial() void {
    if (sequence>0) std.debug.print("{{\"pref_group\":{d},\"arm\":{d},\"other\":{d},\"next\":{d},\"sent_other\":{d},\"sent_next\":{d},\"other_calls\":{d},\"next_calls\":{d}}}\n", .{sequence,arm,offered[0],offered[1],issued[0],issued[1],prefetch_calls[0],prefetch_calls[1]});
    const arms=[_]u32{ORDER};
    arm=arms[sequence];sequence+=1;
    offered=.{0,0};issued=.{0,0};prefetch_calls=.{0,0};
}
'''.replace('ORDER',','.join(map(str,arms)))
    p.write_text(s)
    p=root/'zig/src/families/dsv41/model.zig';p.write_text(edit(p.read_text(),'        const Group = struct { ch: prompt.Chunk,','        round.startTrial();\n        const Group = struct { ch: prompt.Chunk,'))
    p=root/'zig/src/families/dsv41/lanes_main.zig';s=p.read_text()
    s=edit(s,'    const arms=[_]i64{2,3,2,3,3,2,3,2,2,3};','    var batch_steps:u64=0;')
    s=edit(s,'            cfg.k.draft_slack=arms[admitted/4];','            batch_steps=0;')
    s=edit(s,'        step_ns += step_end - s0;', '        step_ns += step_end - s0;\n        batch_steps += step_end - s0;')
    s=edit(s,r'\"slack\":{d}',r'\"steps_ns\":{d}');s=edit(s,'finished/4,core.rule.k.draft_slack','finished/4,batch_steps')
    p.write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(root/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
