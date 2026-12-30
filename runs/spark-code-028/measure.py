"""Check raw FP32 results for both tile sizes before admitting any timing result."""
from pathlib import Path
from statistics import mean
import json,sys,subprocess
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-gather-adaptive-draft/profile.json')
def run(name,tasks,ref):
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks,profile,out,read(r/'trace-build.json')['sha256'],expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists() and read(out/'engine-transaction.json')['phase']=='restored':
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-028/'+name],check=True)
    data=read(out/'profile.json')
    def replies(d):return {x['name']:x['reply'] for x in d['head'] if 'reply' in x}
    assert len(replies(data))==4 and replies(data)==replies(read(ref))
    ranks={}
    for role in ('head','worker'):
        raw=[x for x in data[role] if 'down_bm' in x]
        assert len(raw)==240 and [x['layer'] for x in raw]==[li for li in range(40) for _ in range(6)]
        result={}
        for arm in (0,16,32):
            layers=[]
            for li in range(40):
                pair=[x for x in raw if x['layer']==li and x['down_bm']==arm]
                assert len(pair)==2 and pair[0]['rep']+pair[1]['rep']==5
                assert all(x['words']==x['rows']*7*5120 and x['ms']>0 for x in pair)
                layers.append(dict(layer=li,ms=mean(x['ms'] for x in pair),different=sum(x['different'] for x in pair),nonfinite=sum(x['nonfinite'] for x in pair),words=sum(x['words'] for x in pair)))
            result[str(arm)]={k:sum(x[k] for x in layers) for k in ('ms','different','nonfinite','words')}
        assert result['0']['different']==result['0']['nonfinite']==0
        ranks[role]=result
    exact=[a for a in ('16','32') if all(node[a]['different']==node[a]['nonfinite']==0 for node in ranks.values())]
    chosen=(min(exact,key=lambda a:max(node[a]['ms']/node['0']['ms'] for node in ranks.values())) if exact else None) if name=='train' else read(r/'train/result.json')['chosen']
    passed=bool(chosen in exact and all(node[chosen]['ms']<node['0']['ms'] for node in ranks.values()))
    write_json(out/'result.json',dict(ranks=ranks,arms_bit_exact=exact,chosen=chosen,gate_up_faster_both=passed,answers_exact_against_native=4,final_layer_output_used_for_decode='incumbent',timed_work='shared list construction and incumbent shared kernel plus routed row mapping, padding, native-order scatter, raw FP32 down'))
    print(name,chosen,passed,ranks,flush=True)
run('train',read('runs/spark-code-012/workloads.json')['train'],'runs/spark-code-013/measure/profile.json')
run('transfer',read('runs/spark-code-013/transfer-prompts.json'),'runs/spark-code-013/transfer-baseline/profile.json')
