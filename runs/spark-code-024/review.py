from pathlib import Path
import json
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock,propose_patch
from spark_rsi.bench import preflight
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
limits=read(r/'kernel-limits.json')
assert limits['head']==limits['worker'] and set(limits['head']['max_threads'].values())=={256}
write_json(r/'next-proposal/review.json',dict(status='rejected',reason='The proposed 512-thread block exceeds CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK=256 on both ranks for all three loaded gate/up FOLD=1 NT=4 kernels.',launches_executed=0,hardware_evidence='../kernel-limits.json'))
feedback="""Real driver query: all 3 deployed grouped MMA FOLD=1 NT=4 functions have CUDA MAX_THREADS_PER_BLOCK=256 on each rank. The 512-thread proposal was rejected. All existing block sizes, work list counts, grid dimensions and the math order are fixed by the cubin. Avoid extra streams or anything requiring new driver bindings. Optimize data movement inside promptBatch, leaving prompt() and kernels alone. The four D2D copies per group include an FP32 output scatter after prompt() that is consumed only by the caller's NCCL gathers. An explicit, conservative caller opt-in lets promptBatch use its packed output directly, while other callers need the existing scatter. Propose a single source edit for an additional entry point or argument retaining the current behavior for old callers (Zig has no default function arguments). Specify the exact companion caller edit needed to use packed workspace offsets in the gather. Do not merely add a path that no caller can use, discard output, or run NCCL inside the expert module. This is an incremental experiment, not a candidate for 5x alone. Training prefill experts cost 342 ms/rank, total 667 ms, four requests, engine-level goal 357 ms/burst including decode. Respond with the exact old and new function-level code. No test input or output is available. Prefer a tiny pre-existing-API change: the callee can skip each scatter if the requested destination already equals the source address, and the caller opts in by pointing the group's output at the packed slice and using that same pointer for the gather on the grouped path. The fallback must still write to the original per-request buffer."""
cfg=read('domains/spark/engine-config.json')
with pair_lock():
    preflight(cfg)
    propose_patch(cfg,r/'warm/train/profile.json',r/'parent-src',r/'reviewed-proposal',feedback,previous=r/'api',target='grouped-prefill-hotspot')
