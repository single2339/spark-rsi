import sys,json,subprocess
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');arms={}
for f in r.glob('*/screen/result.json'):
    d=read(f);rows=d['rows']
    arms[f.parent.parent.name]=dict(score=list(d['scores'].values())[0],match=d['match'],rounds=sum(x['speculative']['rounds'] for x in rows),accepted=sum(x['speculative']['accepted'] for x in rows))
choices=[x for x in ('CAP5','ADAPT') if x not in arms]
prompt=f"""You are deciding whether to spend one last training run before freezing a single-stream engine patch. Observed development arms {arms}. Prior same-state full-width shadow prefix counts were {read(r/'training-evidence.json')['correct_prefixes_by_width']}. Choose FREEZE if another width is unlikely to improve; otherwise choose at most one of {choices}. CAP5 has larger GPU block than CAP3. ADAPT selects cap5 only after a verification just committed at least three tokens, cap3 otherwise. Do not see independent prompts or use them for this selection. Return JSON 'decision' and 'reason'. No markdown."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=300,chat_template_kwargs={'thinking':False})
write_json(r/'last-feedback-input.json',body)
with pair_lock():
    bench.preflight(cfg)
    with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
write_json(r/'last-feedback-response.json',resp)
answer=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
label=answer['decision'];assert label in ['FREEZE',*choices]
write_json(r/'last-feedback.json',answer);print(answer,flush=True)
if label!='FREEZE':
    for command in ([sys.executable,str(r/'prepare.py'),label],[sys.executable,'-m','spark_rsi.engine_code','build','--proposal',str(r/label),'--out',str(r/label/'build')],[sys.executable,'-u',str(r/'service.py'),'screen',label]):
        subprocess.run(command,check=True)
