from pathlib import Path
import tempfile,subprocess,difflib
p=Path(__file__).parent
f='zig/src/families/dsv41/round.zig'
orig=(Path('runs/spark-code-001/upstream')/f).read_text()
patch=Path('runs/spark-code-008/trace.patch').read_bytes()
marker=b'--- a/'+f.encode()+b'\n';assert patch.count(marker)==1
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)/f;t.parent.mkdir(parents=True);t.write_text(orig)
 subprocess.run(['/usr/bin/git','apply','-'],cwd=tmp,input=marker+patch.split(marker,1)[1],check=True)
 s=t.read_text()
helper='''const ProfileFn = *const fn () callconv(.c) c_int;
var capture_driver: ?std.DynLib = null;
var capture_round: usize = 0;
fn captureEvent(comptime name: [:0]const u8) !void {
    if (capture_driver == null) capture_driver = try std.DynLib.open("libcuda.so.1");
    const event = capture_driver.?.lookup(ProfileFn, name) orelse return error.NoProfilerSymbol;
    if (event() != 0) return error.CounterControlFailed;
}
'''
s=s.replace('const ReadSegment =',helper+'const ReadSegment =')
before='        try start.record(e.s);'
assert s.count(before)==1
s=s.replace(before,'''        if (li == 0) capture_round += 1;
        const selected = (capture_round == 1 or capture_round == 13) and (li >= 3 and li <= 5);
        if (selected) try captureEvent("cuProfilerStart");
'''+before)
i=s.index('        try readWeights(e, li')
s=s[:i]+'''        if (selected) {
            try captureEvent("cuProfilerStop");
            std.debug.print("{{\\"counter_round\\":{d},\\"layer\\":{d},\\"rows\\":{d}}}\\n", .{capture_round,li,R});
        }
'''+s[i:]
delta=''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode()
(p/'trace.patch').write_bytes(Path('domains/spark/patches/grouped-prefill-coalesce/candidate.patch').read_bytes()+delta)
