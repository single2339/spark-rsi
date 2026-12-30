import json,subprocess,tempfile
from pathlib import Path
from statistics import median,mean
from build import compile_patch,cfg
from source import sources,patch,sha,replace
from spark_rsi.evolve import write_json
r=Path(__file__).parent
L='zig/src/families/dsv41/lanes.zig'
M='zig/src/families/dsv41/lanes_main.zig'
def diagnostic(arm):
    root=r/arm; out=r/(arm+'-WALL')
    if (out/'build/builds.json').exists():return out
    orig,parent=sources()
    with tempfile.TemporaryDirectory() as tmp:
        for name,value in orig.items():
            f=Path(tmp)/name; f.parent.mkdir(parents=True,exist_ok=True);f.write_text(value)
        subprocess.run(['git','apply','-'],cwd=tmp,input=(root/'candidate.patch').read_bytes(),check=True)
        src={k:(Path(tmp)/k).read_text() for k in orig}
    replace(src,L,'pub const Profile = struct {','pub const Profile = struct {\n    last_verify_ns: u64 = 0,')
    sig='    fn verifyFnImpl(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {'
    anchor=sig+'\n        const self = of(ptr);'
    replace(src,L,anchor,anchor+'\n        const verify_start = if (self.prof != null) self.m.now() else 0;')
    replace(src,L,'            p.send += t1 - t0;','            p.last_verify_ns = m.now() - verify_start;\n            p.send += t1 - t0;')
    replace(src,M,r'\"forward_ns\":{d},',r'\"verify_ns\":{d},\"forward_ns\":{d},')
    replace(src,M,'j.stream.rounds, m.t_forward','j.stream.rounds, ln.prof.?.last_verify_ns, m.t_forward')
    changes=patch(orig,src);out.mkdir()
    (out/'candidate.patch').write_bytes(changes)
    meta=json.loads((root/'proposal.json').read_text())
    write_json(out/'proposal.json',{**meta,'target':arm+'-WALL','instrumented_source_sha256':meta['patch_sha256'],'patch_sha256':sha(changes)})
    compile_patch(cfg,out,out/'build')
    return out
def measure_wall(arm,reference):
    import sys
    out=diagnostic(arm);path=out/'phases-independent'
    if not (path/'health-after.json').exists():subprocess.run([sys.executable,str(r/'profile.py'),out.name,'independent'],check=True)
    raw=json.loads((path/'profile.json').read_text())['head']
    normal=json.loads((r/arm/'phases-independent/profile.json').read_text())['head']
    steps=lambda records:[(x['verify_request'],x['round'],x['before'],x['committed']) for x in records if 'verify_request' in x]
    assert steps(raw)==steps(normal)
    assert {x['name']:x['reply'] for x in raw if 'reply' in x}==reference
    times=sorted(x['verify_ns']/1e6 for x in raw if 'verify_ns' in x)
    assert times and min(times)>0 and all(x['verify_ns']>=x['forward_ns'] for x in raw if 'verify_ns' in x)
    res=dict(rounds=len(times),mean_ms=mean(times),p50_ms=median(times),p95_ms=times[(len(times)*95-1)//100])
    write_json(path/'metrics.json',res);return res
