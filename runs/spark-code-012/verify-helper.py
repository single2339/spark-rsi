"""Compile the edited helper with bounds checks and compare against the training replay plus edge cases."""
from pathlib import Path
import json,random,runpy,tempfile,subprocess,base64,struct
p=Path(__file__).parent
fn='zig/src/families/dsv41/lanes.zig'
with tempfile.TemporaryDirectory() as tmp:
 src=Path(tmp)/fn;src.parent.mkdir(parents=True);src.write_bytes((Path('runs/spark-code-001/upstream')/fn).read_bytes())
 subprocess.run(['/usr/bin/git','apply','--include='+fn,'-'],cwd=tmp,input=(p/'service/candidate.patch').read_bytes(),check=True)
 s=src.read_text();helper=s[s.index('    fn extendSpan('):s.index('    fn probabilitiesFn(')]
ref=runpy.run_path('runs/spark-code-011/copy-extension.py')['extend']
def read(x):return json.loads(Path(x).read_text())
def cases():
 yield [],[],0
 yield [1,2,3,4],[],12
 yield [1,2,3], [1,2,3],3
 yield [1,2,3,4,1,2],[3,9],1
 rnd=random.Random(12012)
 for i in range(160):
  h=[rnd.randrange(6) for _ in range(rnd.randrange(5,96))]
  at=rnd.randrange(len(h)-4);k=rnd.randrange(1,9)
  draft=(h[at:at+k]+[17,18,19])[:k]
  yield h,draft,rnd.randrange(1,13)
 for sub in ['runs/spark-code-009/wide-draft/measure','runs/spark-code-011/candidate-counters/measure']:
  r=Path(sub);prof=read(r/'profile.json')['head'];qs=read(r/'protocol.json')['requests']
  answers={x['name']:x['reply'] for x in prof if 'reply' in x}
  for x in prof:
   if 'draft_slot' in x:slot=x['draft_slot'];anchor=x['q0'];variants=[x['draft']]
   elif x.get('wide_draft')==8:
    slot=x['slot'];anchor=x['anchor'];variants=[[v for v, in struct.iter_unpack('<q',base64.b64decode(x[k]))] for k in ('original','predicted')]
   else:continue
   q=qs[slot];h=(q['prompt']+answers[q['name']])[:anchor+1]
   assert h[-1]==x['id']
   for v in variants:yield h,v,12
code='const std = @import("std");\n'+helper+'''
fn check(h: []const u32,d: []const u32,cap: usize,expect: []const u32) !void {
    var buf: [12]u32 = undefined;
    const n=extendSpan(h,d,buf[0..cap]);
    if (!std.mem.eql(u32,buf[0..n],expect)) return error.Mismatch;
}
pub fn main() !void {
'''
lit=lambda a:'&.{'+','.join(map(str,a))+'}'
total=0;active=0
for h,v,cap in cases():
 x=ref(h,v,True)[:cap] if v and cap>len(v) else []
 if len(x)<=len(v):x=[]
 code+=f'    try check({lit(h)}, {lit(v)}, {cap}, {lit(x)});\n';total+=1;active+=bool(x)
code+='}\n'
host='nash@spark-a0d6.local';ssh=['/usr/bin/ssh','-oBatchMode=yes',host]
d=subprocess.check_output(ssh+['mktemp -d /tmp/rsi-span-XXXXXXXX'],text=True).strip()
assert d.startswith('/tmp/rsi-span-') and d.split('-')[-1].isalnum()
subprocess.run(ssh+[f'cat > {d}/helper.zig'],input=code.encode(),check=True)
im=read('runs/spark-code-011/build/recipe.json')['image']
subprocess.run(ssh+[f'docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 2 --memory 2g -e HOME=/tmp -v {d}:/work -w /work --entrypoint /opt/zig/zig {im} run -O ReleaseSafe helper.zig'],check=True)
subprocess.run(ssh+[f'rm -f {d}/helper.zig && rmdir {d}'],check=True)
(p/'helper-check.json').write_text(json.dumps(dict(cases=total,extensions=active,mode='ReleaseSafe'),indent=2)+'\n')
print(total,active)
