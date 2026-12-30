import subprocess,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.engine_code import pair_lock
p=Path(__file__).parent
def run(host):
    prefix=['/usr/bin/ssh','-oBatchMode=yes',host]
    d=subprocess.check_output(prefix+['mktemp -d /tmp/rsi-counter.XXXXXXXX'],text=True).strip()
    assert d.startswith('/tmp/rsi-counter.') and d.replace('/tmp/rsi-counter.','').isalnum()
    subprocess.run(prefix+[f'cat > {d}/calibrate.cu'],input=(p/'calibrate.cu').read_bytes(),check=True)
    subprocess.run(prefix+[f'/usr/local/cuda/bin/nvcc -O3 -arch=sm_121 -o {d}/probe {d}/calibrate.cu'],check=True)
    tests={'native':f'{d}/probe','metrics':'/usr/local/cuda/bin/ncu --query-metrics --query-metrics-mode all | grep -E "^(dram__bytes_read.sum|lts__t_sectors_op_read.sum|lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum) "',
           'profile':f'/usr/local/cuda/bin/ncu --clock-control none --cache-control none -k calibration_read --metrics dram__bytes_read.sum,lts__t_sectors_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum --csv --page raw --print-units base {d}/probe'}
    out={'dir':d}
    for name,cmd in tests.items():
        r=subprocess.run(prefix+[cmd],capture_output=True,text=True,timeout=90)
        out[name]={'rc':r.returncode,'out':r.stdout,'err':r.stderr}
    (p/(host.split('@')[1]+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(host,out['native'],out['profile']['out'][-1500:],out['profile']['err'][-400:],flush=True)
with pair_lock(), ThreadPoolExecutor(2) as pool:
    list(pool.map(run,['nash@spark-8a95.local','nash@spark-a0d6.local']))
