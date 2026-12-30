"""Read launch limits for exactly the deployed FOLD=1, NT=4 MMA specialization."""
import ctypes as C
import hashlib,json,re,subprocess
from pathlib import Path
p=Path('deepseek-1017-data/hf/tensorfold-dsv41/kit-abe07c7d/kit/cubins/experts_cb.cubin')
names=set(re.findall(r'\b(_ZN8tf_exl3x18grouped_mma_kernelILi2ELi\d+ELi\d+ELb1ELi4EE\w+)',subprocess.check_output(['readelf','-Ws','--wide',str(p)],text=True)))
assert names
lib=C.CDLL('libcuda.so.1')
def check(name,*args):
    code=getattr(lib,name)(*args)
    if code:raise RuntimeError(name,code)
check('cuInit',0);dev=C.c_int();check('cuDeviceGet',C.byref(dev),0)
ctx=C.c_void_p();check('cuDevicePrimaryCtxRetain',C.byref(ctx),dev)
try:
    check('cuCtxSetCurrent',ctx)
    mod=C.c_void_p();check('cuModuleLoad',C.byref(mod),str(p).encode())
    try:
        stats={}
        for name in sorted(names):
            fun=C.c_void_p();check('cuModuleGetFunction',C.byref(fun),mod,name.encode())
            limit=C.c_int();check('cuFuncGetAttribute',C.byref(limit),0,fun)
            stats[name]=limit.value
    finally:check('cuModuleUnload',mod)
finally:check('cuDevicePrimaryCtxRelease_v2',dev)
print(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),max_threads=stats)))
