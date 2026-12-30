"""Compile the actual deployed candidate callback body with checked arithmetic against its fallback contract."""
import json,subprocess,tempfile
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent;read=lambda p:json.loads(Path(p).read_text())
f='zig/src/families/dsv41/lanes.zig'
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/f;p.parent.mkdir(parents=True);p.write_bytes((Path('runs/spark-code-001/upstream')/f).read_bytes())
 subprocess.run(['git','apply','--include='+f,'-'],cwd=d,check=True,input=(r/'service/candidate.patch').read_bytes());s=p.read_text()
a=s.index('    fn stopBoundedDraft(');b=s.index('    /// The chance that each held draft lands',a);method=s[a:b]
h="""const std=@import("std");
const lanes=struct {
 const Stream=struct {
   eos:[]const u32=&.{}, gate:?bool=null, force:struct{items:[]const u32=&.{}}=.{}, sampling:?struct{temperature:f32}=null,
   fn isEos(s:*const Stream,t:u32)bool{return std.mem.indexOfScalar(u32,s.eos,t)!=null;}
 };
};
const State=struct {nheld:usize=0, held:[8]u32=@splat(9)};
const Map=struct {state:?*State=null, fn getPtr(m:*Map,_:*lanes.Stream)?*State{return m.state;}};
const Lanes=struct {
 streams:Map=.{},
 fn of(p:*anyopaque)*Lanes {return @ptrCast(@alignCast(p));}
"""+method+"""
};
pub fn main()!void{
 var l=Lanes{};var state=State{};var s=lanes.Stream{};
 if(Lanes.stopBoundedDraft(&l,&s,5)!=5)return error.MissingState;
 l.streams.state=&state;
 for(0..9)|k|{state.nheld=k;
 for(0..10)|req|{
 for(0..4)|eos_case|{
     s.eos=switch(eos_case){0=>&.{},1=>&.{2},2=>&.{3},else=>&.{2,3}};
 for(0..5)|policy|{
     s.gate=if(policy==1) true else null;
     s.force.items=if(policy==2) &.{7} else &.{};
     s.sampling=if(policy==3) .{.temperature=0.75} else if(policy==4) .{.temperature=0.0} else null;
 for(0..9)|pos|{
     state.held=@splat(9);
     if(pos<8){state.held[pos]=2;if(pos+1<8) state.held[pos+1]=3;}
     var expected=req;
     if(req<=k and policy!=1 and policy!=2 and policy!=3 and eos_case!=0){
         const first=if(eos_case==2) pos+1 else pos;
         expected=@min(req,first+1);
     }
     if(Lanes.stopBoundedDraft(&l,&s,@intCast(req))!=expected)return error.WrongPrefix;
 }}}}}
}
"""
cfg=read('domains/spark/engine-config.json');host=cfg['hosts'][1];ssh=['/usr/bin/ssh','-oBatchMode=yes',host];im=read('runs/spark-code-003/build/recipe.json')['image']
with pair_lock():
 d=subprocess.check_output(ssh+['mktemp -d /tmp/rsi-eos-XXXXXXXX'],text=True).strip();assert d.startswith('/tmp/rsi-eos-') and d.split('-')[-1].isalnum()
 try:
  subprocess.run(ssh+[f'cat > {d}/test.zig'],input=h.encode(),check=True)
  subprocess.run(ssh+[f'docker run --rm --network none --cpus 2 --memory 2g --user "$(id -u):$(id -g)" -e HOME=/tmp -v {d}:/work:ro --entrypoint /bin/sh {im} -c "cd /tmp && /opt/zig/zig run --cache-dir /tmp/zig-local --global-cache-dir /tmp/zig-global -O ReleaseSafe /work/test.zig"'],check=True)
 finally:subprocess.run(ssh+[f'rm -f {d}/test.zig && rmdir {d}'],check=True)
write_json(r/'helper-check.json',dict(cases=9*10*4*5*9+1,mode='ReleaseSafe',compiled_actual_helper=True))
