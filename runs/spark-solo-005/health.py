import json,sys
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import ssh,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
release=Path(sys.argv[1])
read=lambda p:json.loads(Path(p).read_text())
imgs=read(release/'images.json')
version=imgs['head']['tag'].split(':')[-1]
cfg=read('domains/spark/engine-config.json')
with pair_lock():
 state=bench.preflight(cfg); ranks={}
 for role,build in imgs.items():
    host=build['host']
    facts=ssh(host,'test ! -e ~/.local/state/spark-rsi/lease && docker inspect --format "{{.State.Running}} {{.Image}} {{.Config.Image}}" dsv41-1017-exl3-tf && docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()
    assert facts[:4]==['true',build['image'],build['tag'],build['binary']],facts
    ranks[role]=dict(tag=facts[2],image=facts[1],binary=facts[3])
 path='~/.local/state/spark-rsi/deployments/'+version
 assert ssh(imgs['head']['host'],f'cmp -s ~/deepseek-1017-release/scripts/local.sh {path}/local.sh.{version} && test -x {path}/rollback.sh && test ! -e ~/deepseek-v41-tensorfold/optimization-maintenance && echo ok').strip()=='ok'
 write_json(r/'final-health.json',dict(health=state,ranks=ranks,rollback=path+'/rollback.sh'))
