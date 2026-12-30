import json
from pathlib import Path
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');src=Path('runs/spark-code-001/upstream/zig/src/families/dsv41/round.zig').read_text()
q="""Your first experiment rejected disabling next-layer or all prefetch versus parent 023. This experiment did not apply the failed 031 draft change. Use only these training results. Propose two edits at the single prefetch behind wo_b, competing with parent on six balanced native triplets then service gates. Candidate 1: same 8 MiB but prefetch shared gate+up earlier, before router after hc_ffn. Candidate 2: retain original use-order but increase the cap to 16 MiB, which may cover more shared weights. Explain how to test actual covered byte ranges per rank, risk of eviction and how each might fail. Full target math unchanged. Do not attribute elapsed time directly to DRAM traffic. Select best positive training-only arm or choose none. Return JSON with four short strings hypothesis, priority, capacity, reject."""
body=dict(model=cfg['model'],temperature=0,max_tokens=900,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+'\n'+json.dumps(read(r.parent/'selection.json'))+'\n'+src[src.index('    // the prefetch behind wo_b:'):src.index('/// Model.moe',src.index('    // the prefetch behind wo_b:'))])])
write_json(r/'input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(isinstance(v.get(k),str) for k in ('hypothesis','priority','capacity','reject'));write_json(r/'proposal.json',v)
