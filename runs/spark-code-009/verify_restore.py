from pathlib import Path
from datetime import datetime,timezone
import json,subprocess,sys
from spark_rsi.bench import health
from spark_rsi.engine_code import pair_lock,ssh

root=Path(__file__).parent
d=root/sys.argv[1]
with pair_lock():
    cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
    tx=json.loads((d/'engine-transaction.json').read_text())
    original=json.loads((Path('runs/spark-code-003/build/builds.json')).read_text())['original']
    assert tx['phase']=='restored'
    h=health(cfg)
    assert h['status']=='ok' and h['model']==cfg['model'] and not h['warming']
    obs={'time':datetime.now(timezone.utc).isoformat(),'health':h,'nodes':{}}
    lib=Path('spark_rsi/engine_remote.py').read_text().split('if __name__')[0]
    check='\ns=summary(inspect(NAME),sys.argv[1]); s["lease_released"]=not (ROOT/"lease").exists(); s["maintenance_marker"]=(WATCH/"optimization-maintenance").exists(); print(json.dumps(s))'
    for host,role in tx['nodes']:
        r=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',host,'python3 - '+role],input=lib+check,text=True,capture_output=True,check=True)
        n=json.loads(r.stdout)
        n['pid1_sha256']=ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]
        assert all(n[k]==v for k,v in tx['originals'][role].items())
        assert n['lease_released'] and n['pid1_sha256']==original[role] and (role!='head' or not n['maintenance_marker'])
        obs['nodes'][host]=n
    (d/'final-health.json').write_text(json.dumps(obs,indent=2)+'\n')
