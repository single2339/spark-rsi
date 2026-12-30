"""Query the compiled diagnostic kernels without dispatching any GPU workload."""
import json,hashlib,subprocess,shlex
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
b=json.loads((r/'trace-build.json').read_text())
stage=json.loads((r/'proposal.json').read_text())['stages']
remote='''
import ctypes as c,sys,hashlib,json
lib=c.CDLL("libcuda.so.1")
def call(name,*args):
    code=getattr(lib,name)(*args)
    if code: raise RuntimeError((name,code))
def out(name,*args):
    v=c.c_int()
    call(name,c.byref(v),*args)
    return v.value
call("cuInit",0)
dev=out("cuDeviceGet",0)
ctx=c.c_void_p()
call("cuDevicePrimaryCtxRetain",c.byref(ctx),dev)
call("cuCtxSetCurrent",ctx)
module=c.c_void_p()
data=sys.stdin.buffer.read()
call("cuModuleLoadData",c.byref(module),c.c_char_p(data))
res=dict(cubin_sha256=hashlib.sha256(data).hexdigest(),sm_count=out("cuDeviceGetAttribute",16,dev),max_threads_per_sm=out("cuDeviceGetAttribute",39,dev),kernels={})
for name,tile,stages in SPECS:
    f=c.c_void_p()
    call("cuModuleGetFunction",c.byref(f),module,name.encode())
    ds=stages*(tile*72*2+4*8*64*4)
    blocks=out("cuOccupancyMaxActiveBlocksPerMultiprocessor",f,128,c.c_size_t(ds))
    res["kernels"][name]=dict(registers_per_thread=out("cuFuncGetAttribute",4,f),static_bytes=out("cuFuncGetAttribute",1,f),dynamic_bytes=ds,local_bytes_per_thread=out("cuFuncGetAttribute",3,f),max_blocks_per_sm=blocks,blocks_at_zero_dynamic_bytes=out("cuOccupancyMaxActiveBlocksPerMultiprocessor",f,128,c.c_size_t(0)))
call("cuModuleUnload",module)
call("cuDevicePrimaryCtxRelease_v2",dev)
print(json.dumps(res))
'''.replace('SPECS',repr([('gate16',16,3),('gateDirect',16,3),('gateMixed',32,stage),('gateSparse',16,stage),('gateDense',32,stage)]))
def ssh(host,cmd,data=None):
 return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',host,cmd],input=data,capture_output=True,check=True,timeout=60).stdout
with pair_lock():
 preflight(cfg)
 blob=ssh(cfg['hosts'][1],'cat '+shlex.quote(b['work']+'/src/zig/src/families/dsv41/read.cubin'))
 report={role:json.loads(ssh(host,'python3 -c '+shlex.quote(remote),blob)) for host,role in zip(cfg['hosts'],['head','worker'])}
 assert report['head']==report['worker'] and report['head']['cubin_sha256']==hashlib.sha256(blob).hexdigest()
 preflight(cfg)
(r/'occupancy.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['head'])
