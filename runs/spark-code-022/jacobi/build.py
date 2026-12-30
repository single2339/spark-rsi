from pathlib import Path
import difflib,re,tempfile,subprocess
r=Path(__file__).parent
f='zig/src/families/dsv41/model.zig'
base=(Path('runs/spark-code-001/upstream')/f).read_text()
parts=re.split(r'(?=^--- a/)',Path('runs/spark-code-019/prefix/trace.patch').read_text(),flags=re.M)
i=next(i for i,s in enumerate(parts) if s.startswith('--- a/'+f+'\n'))
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/f;p.parent.mkdir(parents=True);p.write_text(base)
    subprocess.run(['git','apply','-'],cwd=tmp,input=parts[i],text=True,check=True)
    src=p.read_text()
anchor='    pub fn fillGroup(m: *Model, inputs: []const FillInput, logits: ?[]f32) !void {'
assert src.count(anchor)==1
src=src.replace(anchor,(r/'wrapper.zig').read_text()+'    fn jacobiSweep(m: *Model, inputs: []const FillInput, logits: ?[]f32, read_begin: ?*const [max_streams]usize, predictions: ?*[max_streams][24]i32) !void {')
src=src.replace('if (inputs.len < 2 or inputs.len > max_streams','if (inputs.len == 0 or inputs.len > max_streams')
src=src.replace('const traced = budget_groups == 3;', 'const traced = false;')
start=src.index('            const last_prompt =',src.index('const backbone = m.now();'))
end=src.index('            if (m.dr)',start)
s=src[start:end]
s=s.replace('const last_prompt = std.mem.indexOfScalar(i32, input.seq, 128822) orelse return error.BadChunk;', 'if (predictions) |pred| {\n            const last_prompt = read_begin.?[input.slot];\n            if(last_prompt < ch.start or input.seq.len-last_prompt>24) return error.BadJacobiWindow;')
a=s.index('                std.debug.print("{{');b=s.index('\n',a)
s=s[:a]+'                pred[input.slot][abs-last_prompt]=@intCast(best);'+s[b:]+'            }\n'
src=src[:start]+s+src[end:]
parts[i]=''.join(difflib.unified_diff(base.splitlines(True),src.splitlines(True),'a/'+f,'b/'+f))
(r/'trace.patch').write_text(''.join(parts))
if __name__=='__prepare__':
    pass
else:
    builder=Path('runs/spark-code-009/build-trace.py')
    exec(compile(builder.read_text(),str(builder),'exec'),{'__file__':__file__})
