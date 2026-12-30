import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent;read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
s=Path('runs/spark-code-001/upstream/zig/src/families/dsv41/round.zig').read_text()
question="""Review one new real TensorFold source experiment on ordinary TP2 DGX Sparks for four FIFO requests. Actual experts are bandwidth intensive; SRAM L2 is 24 MiB per rank. The existing async stream prefetches dense weights behind decode kernels, with 16, 8, 4 MiB budgets, and joins later. A prior horizon-only edit regressed 6.54% in training. Propose and falsify suppressing only next-layer prefetch behind the expert stage versus suppressing all decode weight prefetch vs stock. Do not change target math, synchronization unrelated to the prefetch, cache or draft policy. Choose the direction to expect, and a distinctly higher-impact exact idea: coalesce identical compressed trellis blocks across distinct experts active in a target wave, constrained by actual measured duplicate counts. Whole-page entropy alone cannot detect identical blocks across experts. Note that prefetch logical bytes are not off-chip traffic. Return JSON with four short string fields hypothesis, trial, safety, next_falsifier. No commands."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=question+'\n'+s[s.index('    fn prefetch(rd:'):s.index('    pub const max_clocks')]+s[s.index('    // the prefetch behind the experts'):s.index('const prefetch_budget:')])],max_tokens=1100,temperature=0,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'response.json',raw)
txt=raw['choices'][0]['message']['content'].strip()
if txt.startswith(chr(96)*3):txt=txt.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
p=json.loads(txt);assert all(isinstance(p.get(k),str) for k in ('hypothesis','trial','safety','next_falsifier'));write_json(r/'proposal.json',p)
