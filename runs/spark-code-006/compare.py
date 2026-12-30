from pathlib import Path
import json,sys
from spark_rsi.engine_code import CodeController,measure_grouped,pair_lock,ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
t=read(r/'workloads.json')
n=int(sys.argv[1]);out=r/f'api-{n}'
with pair_lock():
 out.mkdir()
 base=read('runs/spark-code-005/api-r3/protocol.json')['profile']
 hashes={s:read(p)['candidate'] for s,p in [('baseline','runs/spark-code-005/service-builds.json'),('candidate',r/'build/builds.json')]}
 profiles={'baseline':base,'candidate':{**base,'round_rows':n}}
 write_json(out/'protocol.json',dict(profiles=profiles,hashes=hashes,repeats=4,model=cfg['model'],workloads=t))
 overall={'recommended':'baseline','status':'running'}
 write_json(out/'decision.json',overall)
 try:
  with CodeController(cfg,out) as c:
   class Arm:
    def apply(self,profile):
     label=profile['build']
     c.switch(profiles[label],hashes[label])
     for host,role in c.nodes:
      assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==hashes[label][role]
   arm=Arm()
   def measure(cfg,tasks,policy): return measure_grouped(cfg,tasks,policy,c,out)
   reg={}
   for label in profiles:
    arm.apply({'build':label})
    sample=measure(cfg,t['regression'],cfg['engine_client_policy'])
    write_json(out/('regression-'+label+'.json'),sample)
    assert not sample['faults'] and sample['metrics']['quality_pass_rate']==1
    reg[label]={x['id']:(x['text'],x['engine']['token_sha'],x['usage']['completion_tokens'],x['finish_reason']) for x in sample['rows']}
   assert reg['baseline']==reg['candidate']
   for split in ('train','validation','test'):
    decision=compare_engines(arm,cfg,t[split],{'build':'baseline'},{'build':'candidate'},out/split,4,measure=measure)
    overall[split]=decision
    if not decision['accept']:break
   if overall.get('test',{}).get('accept'):overall['recommended']='candidate'
  overall['status']='restored'
 except BaseException as err:
  overall.update(status='failed',error=str(err));raise
 finally:write_json(out/'decision.json',overall)
