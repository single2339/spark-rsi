from pathlib import Path
import subprocess,sys
from spark_rsi.engine_code import pair_lock,phase_profile
from evaluate import read,r,summarize
cfg=read('domains/spark/engine-config.json')
profile=read('runs/spark-code-014/profile.json')
binary=read(r/'trace-build.json')['sha256']
train_test=read('runs/spark-code-020/workloads.json')
splits={
    'train': (train_test['train'],'runs/spark-code-011/candidate-counters/measure'),
    'independent': (train_test['test'],'runs/spark-code-020/independent-baseline'),
    'transfer': (read('runs/spark-code-014/workloads.json')['validation'],'runs/spark-code-014/validation-prefixes')}
for name in sys.argv[1:] or splits:
    tasks,ref=splits[name]
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks,profile,out,binary,expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-021/'+name],check=True)
    assert read(out/'final-health.json')['health']['status']=='ok'
    summarize(out,Path(ref),train=name=='train')
