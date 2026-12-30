from datetime import datetime,timezone
import json
from pathlib import Path
from spark_rsi.bench import health,http_json
from spark_rsi.engine_code import ssh
from spark_rsi.engine_remote import profile_of
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
profile=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/profile.json').read_text())
builds=json.loads((r/'images.json').read_text());roles={}
for role,build in builds.items():
    host=build['host']
    live=json.loads(ssh(host,'docker inspect dsv41-1017-exl3-tf'))[0]
    runhash=ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]
    actual=profile_of(live,role)
    assert live['State']['Running'] and live['Image']==build['image'] and actual==profile and runhash==build['binary']
    roles[role]=dict(host=host,image=live['Image'],tag=live['Config']['Image'],pid1_sha256=runhash,profile=actual,container=live['Id'],started=live['State']['StartedAt'])
cmd='cmp -s ~/deepseek-1017-release/scripts/local.sh ~/.local/state/spark-rsi/deployments/solo-002/local.sh.solo-002 && test -x ~/.local/state/spark-rsi/deployments/solo-002/rollback.sh && test ! -e ~/deepseek-v41-tensorfold/optimization-maintenance && echo verified'
assert ssh(cfg['hosts'][0],cmd).strip()=='verified'
with http_json(cfg['endpoint']+'/v1/models') as f:ids=[d['id'] for d in json.load(f)['data']]
h=health(cfg)
assert h['status']=='ok' and not h['warming'] and cfg['model'] in ids and h['max_batch_size']==8
write_json(r/'live.json',dict(utc=datetime.now(timezone.utc).isoformat(),endpoint=cfg['endpoint']+'/v1',model=cfg['model'],status=h,models=ids,ranks=roles,
    launcher_verified=True,rollback_on_head='/home/nash/.local/state/spark-rsi/deployments/solo-002/rollback.sh'))
