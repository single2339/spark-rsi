"""Generate one source replacement using only incumbent code and training evidence."""
from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
p='zig/src/families/dsv41/'
src=Path('runs/spark-code-009/parent-src')/p/'model.zig'
root=Path('runs/spark-code-001/upstream')/p
body=src.read_text().split('pub fn fillGroup(')[1].split('for (inputs, states, 0..) |input, *state, i|')[0]
target='''            for (states) |*state| {
                const ch = &state.ch;
                try prompt.gather(e, ch, ch.pm, ch.gm);
                prompt.endLayer(ch);
            }'''
assert src.read_text().count(target)==1
prompt='''Propose a minimal compilable replacement for TARGET in TensorFold Zig fillGroup. Optimize actual 4-FIFO TP2 inference. The training batch is 414 prefill rows. Each rank computes all MoE outputs before these independent collectives. Each member has distinct pm and gm. Group the existing per-request NCCL all-gathers using the loaded group API. No arithmetic, data-type or layout changes. Attention outputs still alias shared scratch; do not group attention. End the NCCL group exactly once on every path after a successful start. Do not leave an open group on gather error. Use an inner lexical block for errdefer, then check group end outside that inner block. Do not enclose any device-data consumer in an open group. Preserve prompt.endLayer for all members after successful group end. No imports, undefined helper APIs or global logging. Give JSON with hypothesis, replacement (the complete replacement including indentation), risk and falsifier. This intervention alone cannot prove 5x.\n'''+body+'\nCOMM\n'+(root/'comm.zig').read_text().split('pub fn allGather')[1][:1100]+'\nTARGET\n'+target
cfg=read('domains/spark/engine-config.json')
payload=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=1080,chat_template_kwargs={'thinking':False})
write_json(r/'input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as f:response=json.load(f)
write_json(r/'response.json',response)
v=response['choices'][0]['message']['content'].strip()
if v.startswith(chr(96)*3):v=v.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'proposal.json',json.loads(v))
