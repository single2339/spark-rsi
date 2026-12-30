"""One-shot independent research-style cases. Freeze branch policy before opening these outputs."""
import concurrent.futures,subprocess,sys,time
from pathlib import Path
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.bench import preflight,request_task
from spark_rsi.evolve import write_json
from evaluate import read,r,summarize
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'research.json')
profile=read('runs/spark-code-014/profile.json')
assert (r/'train/summary.json').is_file()
if not (r/'research-original.json').exists():
    with pair_lock():
        preflight(cfg)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            start=time.monotonic()
            rows=list(pool.map(lambda t:request_task(cfg,t,start),tasks))
        write_json(r/'research-original.json',rows)
rows=read(r/'research-original.json')
assert len(rows)==4 and all(row['ok'] for row in rows),rows
for label,build in [('research-base','runs/spark-code-009/trace-build.json'),('research',r/'trace-build.json')]:
    out=r/label
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks,profile if label=='research' else read('runs/spark-code-012/profile.json'),out,read(build)['sha256'],expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-021/'+label],check=True)
    obs={x['name']:x for x in read(out/'profile.json')['head'] if 'reply' in x}
    assert len(obs)==4 and all(obs[row['id']]['token_sha']==row['engine']['token_sha'] and obs[row['id']]['tokens']==row['usage']['completion_tokens'] for row in rows)
summarize(r/'research',r/'research-base')
