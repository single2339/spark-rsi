import subprocess,sys,json
from package import r,cuda_source,sha
from spark_rsi.evolve import write_json
arm=sys.argv[1];out=r/arm/'build';kernel=('#include <cuda_bf16.h>\n#include <stdint.h>\n'+cuda_source(arm)).encode()
digest=sha(kernel)
dest=f'.local/state/spark-rsi/solo-gate-{digest[:18]}'
command=f"""set -eu
umask 077
mkdir -p {dest}
cd {dest}
cat > gate.cu
test "$(sha256sum gate.cu | cut -d' ' -f1)" = {digest}
/usr/local/cuda/bin/nvcc -arch=sm_121 -O3 -Xptxas=-v -cubin gate.cu -o gate.cubin
sha256sum gate.cubin
/usr/local/cuda/bin/nvcc --version"""
p=subprocess.run(['ssh','-o','BatchMode=yes','nash@spark-8a95.local',command],input=kernel,capture_output=True)
(out/'head-ptxas.log').write_bytes(p.stdout+p.stderr)
p.check_returncode()
write_json(out/'head-kernel.json',dict(host='spark-8a95.local',source_sha256=digest,cubin_sha256=p.stdout.decode().split()[0],kernel='tf_solo_gate_up',flags='-arch=sm_121 -O3 -Xptxas=-v -cubin'))
