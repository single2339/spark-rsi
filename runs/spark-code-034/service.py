"""Current service reference: real FIFO-4 original vs incumbent on the two measured workloads."""
import json,os,statistics,subprocess,sys
from functools import partial
from pathlib import Path
from spark_rsi import engine_code as code
from spark_rsi.bench import preflight
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-gather-adaptive-draft/profile.json')
manifest=read('runs/spark-code-023/build/builds.json')
for name,tasks in [('train',read('runs/spark-code-033/workloads.json')['train']),('independent',read(r/'independent-tasks.json'))]:
    out=r/('service-'+name)
    out.mkdir()
    try:
        with code.pair_lock():
            preflight(cfg)
            with code.CodeController(cfg,out) as ctrl:
                write_json(out/'protocol.json',dict(tasks=tasks,original=ctrl.baseline,incumbent=profile,hashes={k:manifest[k] for k in ('original','candidate')},
                    repeats=4,scope='Real natural responses, paired original vs frozen 023. Joint oracle diagnostic not served.'))
                class Arm:
                    def apply(self,s):
                        label=s['build']
                        ctrl.switch({k:v for k,v in s.items() if k!='build'},'original' if label=='original' else manifest['candidate'])
                        for host,role in ctrl.nodes:
                            assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[label][role]
                compare_engines(Arm(),cfg,tasks,{**ctrl.baseline,'build':'original'},{**profile,'build':'candidate'},out,4,measure=partial(code.measure_grouped,controller=ctrl,out=out))
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
    times={'original':[],'023':[]}
    for i in range(4):
        seen=[]
        for arm,tag in [('baseline','original'),('candidate','023')]:
            s=read(out/f'{i}-{arm}.json')
            assert s['metrics']['slo_pass_rate']==s['metrics']['quality_pass_rate']==1 and not s['faults']
            rows=s['rows'];assert len(rows)==4 and all(x['ok'] and x['finish_reason']=='stop' for x in rows)
            seen.append({x['id']:(x['engine']['token_sha'],x['usage'],x['text']) for x in rows})
            times[tag].append(s['metrics']['elapsed_s']*1000)
        assert seen[0]==seen[1]
    means={k:statistics.mean(v) for k,v in times.items()};ratio=means['original']/means['023']
    write_json(out/'result.json',dict(batch_ms=times,mean_ms=means,original_5x_budget_ms=means['original']/5,
        rps={k:4000/v for k,v in means.items()},aggregate_ratio=ratio,paired_mean=read(out/'decision.json')['mean_gain'],correct_per_arm=16))
    print(name,ratio,means,flush=True)
