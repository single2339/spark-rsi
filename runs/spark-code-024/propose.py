import hashlib,json,subprocess
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
base=Path("domains/spark/patches/grouped-gather-adaptive-draft")
src=Path("runs/spark-code-001/upstream")
f="zig/src/families/dsv41/model.zig"
def read(p):return json.loads(Path(p).read_text())
tree=(r/"parent-src").resolve()
meta=read(base/"proposal.json")
assert hashlib.sha256((base/"candidate.patch").read_bytes()).hexdigest()==meta["patch_sha256"]
for name,digest in meta["source_files"].items():
    data=(src/name).read_bytes();assert hashlib.sha256(data).hexdigest()==digest
    dest=tree/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
subprocess.run(["/usr/bin/git","apply","-"],cwd=tree,input=(base/"candidate.patch").read_bytes(),check=True)
model=(tree/f).read_text()
body=model.split('    pub fn fillGroup(')[1].split('        for (inputs, states, 0..) |input, *state, i|')[0]
train=[read(Path("runs/spark-code-023/api/train")/f"{i}-candidate.json") for i in range(4)]
evidence=[dict(burst_s=x["metrics"]["elapsed_s"],prefill_s=[q["engine"]["prefill_seconds"] for q in x["rows"]]) for x in train]
write_json(r/"train-evidence.json",evidence)
prompt="""Propose a minimal source edit to TensorFold Zig fillGroup to group TP2 attention AllGather commands after each stream's attention and before ffnMixes. Training times and exact incumbent body follow. Currently pa,ga alias shared scratch between streams. Reuse each stream's own FP32 pm/gm for its pa/ga after their allocation: attnMixes consumes the previous gm before attention writes pa; ffnMixes consumes ga before MoE writes pm. All operations share one ordered CUDA stream. Never change cache, model math, or token generation. Split the loop before ffnMixes. Copy the safe checked NCCL group pattern in this function, keeping all consumers after a successful close; keep the existing expert gather unchanged. Return JSON fields hypothesis, assignments (two Zig assignment lines), attention_boundary (Zig replacement for the single old attention prompt.gather line including the closing brace of the first loop and the opener of a second states/enumerated loop with ch and j established). The first loop will use (inputs,states) without j after the relocation. Make these excerpts compilable.\n"""
cfg=read("domains/spark/engine-config.json")
payload=dict(model=cfg['model'],temperature=0,max_tokens=950,chat_template_kwargs=dict(thinking=False),messages=[dict(role="user",content=prompt+json.dumps(evidence)+body)])
write_json(r/"proposer-input.json",payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as h:raw=json.load(h)
write_json(r/"response.json",raw)
v=raw["choices"][0]["message"]["content"].strip()
if v.startswith(chr(96)*3):v=v.split("\n",1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/"proposal.json",json.loads(v))
