import json,subprocess
from pathlib import Path
from spark_rsi.bench import preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
probe="""import ctypes as c,json
lib=c.CDLL('libcuda.so.1')
assert lib.cuInit(0)==0
device=c.c_int()
assert lib.cuDeviceGet(c.byref(device),0)==0
values={}
for name,attr in [('l2_bytes',38),('persisting_l2_bytes',108),('window_bytes',109),('sm_count',16)]:
    n=c.c_int()
    rc=lib.cuDeviceGetAttribute(c.byref(n),attr,device)
    values[name]=dict(rc=rc,value=n.value)
print(json.dumps(values))"""
with pair_lock():
    health=preflight(cfg)
    nodes={}
    for host in cfg['hosts']:
        raw=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',host,'python3 -'],input=probe,text=True,capture_output=True,check=True)
        nodes[host]=json.loads(raw.stdout)
    write_json(r/'devices.json',dict(nodes=nodes,health=health))
