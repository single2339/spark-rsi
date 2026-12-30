from pathlib import Path
import json,sys,subprocess
from spark_rsi.engine_code import phase_profile,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile={'parallel':8,'drafts':0,'graphs':0}
binary=read(r/'trace-build.json')['sha256']
def analyze(out,ref):
    d=read(out/'profile.json')
    def answers(p):return {x['name']:x['reply'] for x in p['head'] if 'reply' in x and x['reason']=='stop'}
    gold=answers(read(Path(ref)/'profile.json'))
    normal=answers(d)
    assert len(gold)==4
    qs=read(out/'protocol.json')['requests']
    traces=[[x for x in d[role] if 'jacobi_slot' in x] for role in ('head','worker')]
    assert traces[0] and traces[0]==traces[1]
    answers_by_stream={}
    for i,q in enumerate(qs):
        guesses=[14]*96;committed=0;ended=False;advances=[]
        for row in (x for x in traces[0] if x['jacobi_slot']==i):
            p=row['predicted'];g=row['guess'];h=min(24,96-committed)
            assert not ended and len(p)==len(g)==h and g==guesses[committed:committed+h] and row['from']==committed
            gain=0
            for pred,guess in zip(p,g):
                gain+=1
                if pred==1:ended=True;break
                if pred!=guess:break
            assert gain==row['gain']
            guesses[committed:committed+h]=p;committed+=gain;advances.append(gain)
        got=guesses[:committed];want=gold[q['name']]
        answers_by_stream[q['name']]=dict(verified_tokens=got,reference_tokens=want,ended=ended,exact=ended and got==want,
                                          advances=advances,passes=len(advances),length=len(want))
    marks=[x for x in d['head'] if 'jacobi_calls' in x];assert len(marks)==1
    calls=marks[0]['jacobi_calls']
    assert calls==len(set(x['call'] for x in traces[0]))
    perf=[x for x in d['head'] if 'perfect_draft_backbone_ns' in x]
    assert len(perf)==calls+1
    res=dict(exact=sum(x['exact'] for x in answers_by_stream.values()),control_exact=normal==gold,
             calls=calls,sweeps=max(x['pass'] for x in traces[0])+1,elapsed_s=marks[0]['elapsed_ns']/1e9,
             forward_rows=sum(x['rows'] for x in perf[:-1]),target_forward_s=sum(x['perfect_draft_backbone_ns'] for x in perf[:-1])/1e9,
             streams=answers_by_stream)
    write_json(out/'result.json',res)
    print(out.name,{k:v for k,v in res.items() if k!='streams'},flush=True)
    assert res['control_exact'],'Normal replay disagrees with original after probe'
for name,tasks,ref in [('research',read('runs/spark-code-021/research.json'),'runs/spark-code-021/research-base'),
                       ('train',read(r.parent/'workloads.json')['train'],'runs/spark-code-008/route-identity/measure')]:
    # Reserve enough cache for every probe stream up front. Normal decoding stops at natural EOS.
    tasks=[{**t,'max_tokens':128} for t in tasks]
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks,profile,out,binary,expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-022/jacobi/'+name],check=True)
    analyze(out,ref)
