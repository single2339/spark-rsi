"""Generate a paired register-pressure experiment on the exact 018 kernel."""
from pathlib import Path
import json

r = Path(__file__).parent
old = r.with_name('spark-code-018')
proposal = json.loads((r/'proposal.json').read_text())
stage, bound = proposal['stages'], proposal['min_blocks']
cuda = (old/'gate.cu').read_text()
start = cuda.index('template <int CB, int K2, int S, int KB, int G>')
end = cuda.index('extern "C"',start)
body = cuda[start:end]
for a,b in [
    ('int KB, int G>', 'int KB, int G, int NW>'),
    ('bool Compact=false>', 'bool Compact=false, int NW=2>'),
    ('[G][4][4]', '[G][2 * NW][4]'),
    ('8 * TW', '(4 * NW) * TW'),
    ('(2 * warp)', '(NW * warp)'),
    ('bb[2][4]', 'bb[NW][4]'),
    ('m2_decode<CB, K2>', 'm2_decode<CB, K2, NW>'),
    ('j < 2;', 'j < NW;'),
    ('q<4;', 'q<2*NW;'),
    ('q < 4;', 'q < 2 * NW;'),
    ('blockIdx.y * 8', 'blockIdx.y * (4 * NW)'),
    ('warp * 32', 'warp * (16 * NW)'),
    ('K2_, S, 4, G>', 'K2_, S, 4, G, NW>'),
]:
    assert a in body,a
    body = body.replace(a,b)
cuda = cuda[:start]+body+cuda[end:]
start = cuda.index('template<int Mode>')
cuda = cuda[:start]+cuda[start:].replace('template<int Mode>','template<int Mode, int NW=2, int S=2>').replace(',2,true>(', ',S,true,NW>(')
start = cuda.index('extern "C"',start)
end = cuda.index('extern "C"',start+1)
wrapper = cuda[start:end]
cuda = cuda[:end]+wrapper.replace('gateMixed','gateCapped').replace('bounds__(128)',f'bounds__(128,{bound})')+wrapper.replace('gateMixed','gateNarrow').replace('compact<0>',f'compact<0,1,{stage}>')
(r/'gate.cu').write_text(cuda)
s=(old/'replay.zig').read_text().replace('?[5]cuda.Function','?[4]cuda.Function')
s=s.replace('try module.function("gateSparse"), try module.function("gateDense"), try module.function("gateDirect")','try module.function("gateCapped"), try module.function("gateNarrow")')
a=s.index('    const order =');b=s.index('    for (order,',a)
order='    const order = switch(trace_layer%5) {\n'
arms=[16,1,2,3,4]
for i in range(5):
    seq=arms[i:]+arms[:i]
    order+='        '+(str(i) if i<4 else 'else')+' => [_]u32{'+','.join(map(str,[0]+seq+seq[::-1]+[0]))+'},\n'
s=s[:a]+order+'    };\n'+s[b:]
a=s.index('        } else if (size == 16)'); b=s.index('        try b.record',a)
s=s[:a]+'''        } else if (size == 16 or size == 4) {
            const tw:u32=if(size==4) 4*ex.k2_gu[1] else 64;
            try cuda.launch.launch(short_gate.?[0],.{.grid=.{.x=4,.y=@intCast(i/128),.z=@intCast(n*2)},.block=.{.x=128},.shared=3*(16*72*2+4*8*tw*4)},s,args);
        } else {
            const narrow = size==3;
            const cols:u32=if(narrow) 64 else 128;
            const stages:u32=if(narrow) STAGES else 2;
            try cuda.launch.launch(short_gate.?[size],.{.grid=.{.x=1,.y=@intCast(i/cols),.z=@intCast(nc*2)},.block=.{.x=128},.shared=stages*(32*72*2+4*(cols/16)*64*4)},s,&compact);
        }
'''.replace('STAGES',str(stage))+s[b:]
s=s.replace(r'\"words\":{d}',r'\"max_k2\":{d},\"words\":{d}').replace('different,nonfinite,count','different,nonfinite,ex.k2_gu[1],count')
(r/'replay.zig').write_text(s)
orig=r.with_name('spark-code-013')/'prepare.py'
exec(compile(orig.read_text().replace('n_gu, cgu);','n_gu, cgu, ex);'),str(orig),'exec'),{'__file__':__file__})
