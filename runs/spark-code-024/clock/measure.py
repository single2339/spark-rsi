import hashlib,json,subprocess,sys
from pathlib import Path
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.evolve import write_json
r=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
digest=read(r/'build/builds.json')['candidate']['worker']
profile=read('domains/spark/patches/grouped-gather-adaptive-draft/profile.json')
tasks=read(r.parent/'workloads.json')
with pair_lock():
    ssh=['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes']
    dest=f'.local/state/spark-rsi/builds/{digest}'
    exe=dest+'/tf-dsv41-lanes'
    data=subprocess.check_output([*ssh,cfg['hosts'][1],'cat '+exe])
    assert hashlib.sha256(data).hexdigest()==digest
    put=f'set -eu; umask 077; mkdir -p {dest}; p=$(mktemp {dest}/.stage.XXXXXXXX); trap \'rm -f "$p"\' EXIT; cat > "$p"; test "$(sha256sum < "$p" | cut -d" " -f1)" = {digest}; chmod 0555 "$p"; mv "$p" {exe}'
    subprocess.run([*ssh,cfg['hosts'][0],put],input=data,check=True)
for name,reference in [('train','runs/spark-code-023/api/train/0-candidate.json'),('test',r.parent/'original-audit/0-baseline.json')]:
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks[name],profile,out,digest,expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-024/'+r.name+'/'+name],check=True)
    p=read(out/'profile.json')
    expected={q['id']:(q['engine']['token_sha'],q['usage']['completion_tokens']) for q in read(reference)['rows']}
    result={}
    for role,rows in p.items():
        replies={q['name']:(q['token_sha'],len(q['reply'])) for q in rows if 'reply' in q and q['reason']=='stop'}
        if role=="head":
            assert replies==expected,(role,replies,expected)
        else:
            assert not replies
        samples=[q for q in rows if 'prefill_clock_rows' in q]
        if r.name=='warm':
            assert [q['warm_rep'] for q in samples]==[0,1,2]
            verification=[q for q in rows if 'warm_logits_words' in q]
            assert len(verification)==1 and verification[0]['warm_repetitions']==2
            if role=='head':assert verification[0]['warm_logits_words']>0
            samples=samples[1:]
        else:assert len(samples)==1
        for q in samples:assert q['inputs']==4 and q['events']==3+40*(4*7+2)
        summary=read(out/'prefill-clock.json')[role]
        detail={k:v/len(samples) for k,v in summary['exclusive_ms'].items()}
        clock=next(q['round_clock_us'] for q in rows if 'round_clock_us' in q)
        result[role]=dict(prefill_ms=summary['prefill_ms']/len(samples),per_pass_ms=[q['total_ms'] for q in samples],exclusive_ms=detail,decode_rounds=clock['rounds'],decode_moe_us_per_round=clock['moe'][0],answers=replies)
    write_json(out/'result.json',result)
    print(name,{k:(v['prefill_ms'],v['exclusive_ms']['experts'],v['exclusive_ms']['attention_gather']) for k,v in result.items()},flush=True)
