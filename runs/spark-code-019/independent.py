"""Test the frozen kernel on four untouched prompts and check complete output fingerprints."""
from pathlib import Path
import json,subprocess,sys
from spark_rsi.bench import benchmark
from spark_rsi.engine_code import pair_lock,phase_profile,ssh
from spark_rsi.evolve import write_json
from measure import run

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')['test']
original=read('runs/spark-code-003/build/builds.json')['original']
with pair_lock():
    for host,role in zip(cfg['hosts'],['head','worker']):
        assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==original[role]
    answers=benchmark(cfg,tasks,cfg['engine_client_policy'])
write_json(r/'independent-api.json',answers)
assert not answers['faults'] and answers['metrics']['quality_pass_rate']==answers['metrics']['slo_pass_rate']==1
out=r/'independent-baseline'
try:
    with pair_lock():phase_profile(cfg,tasks,read('runs/spark-code-012/profile.json'),out,read('runs/spark-code-009/trace-build.json')['sha256'],expert_markers=False)
finally:
    if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-019/'+out.name],check=True)
run('independent',tasks,out/'profile.json')
fingerprints={a['id']:a['engine']['token_sha'] for a in answers['rows']}
for folder in (out,r/'independent'):
    got={x['name']:x['token_sha'] for x in read(folder/'profile.json')['head'] if 'reply' in x and x['reason']=='stop'}
    assert got==fingerprints,(got,fingerprints)
write_json(r/'independent-quality.json',dict(fingerprints=fingerprints,quality=1,selection=read(r/'measure/summary.json')['selected']))
