from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def collect(h):
    host='nash@'+h
    d=json.loads((r/(h+'.json')).read_text())['dir']
    assert d.startswith('/tmp/rsi-counter.') and d[17:].isalnum()
    ssh=['/usr/bin/ssh','-oBatchMode=yes',host]
    im=subprocess.check_output(ssh+["docker inspect -f '{{.Image}}' dsv41-1017-exl3-tf"],text=True).strip()
    assert len(im)==71 and im.startswith('sha256:')
    ncu='/opt/nvidia/nsight-compute/2025.3.1'
    run=f'docker run --rm --network none --gpus all --cap-add SYS_ADMIN --mount type=bind,src={d},dst=/cal,readonly --mount type=bind,src={ncu},dst={ncu},readonly --entrypoint {ncu}/ncu {im}'
    flags='--clock-control none --cache-control none -k calibration_read --csv --page raw --print-units base'
    res={}
    for tag,metrics in [('fill','lts__d_sectors_fill_sysmem.sum,lts__d_sectors_fill_device.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum')]:
        p=subprocess.run(ssh+[f'{run} {flags} --metrics {metrics} /cal/probe'],capture_output=True,text=True,timeout=90)
        res[tag]=dict(cmd_rc=p.returncode,stdout=p.stdout,stderr=p.stderr)
    write_json(r/(h+'-admin-fill.json'),res)
    print(h,str(res)[-1700:],flush=True)
with pair_lock(),ThreadPoolExecutor(2) as pool:
    list(pool.map(collect,['spark-8a95.local','spark-a0d6.local']))
