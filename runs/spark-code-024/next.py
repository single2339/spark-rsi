from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock,propose_patch
from spark_rsi.bench import preflight
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
# Keep fresh evaluation and test clocks out of the optimization input.
clock=read(r/'warm/train/result.json')['head']
budget=read(r/'result.json')['burst_target_ms']['train']
assert max(clock['exclusive_ms'],key=clock['exclusive_ms'].get)=='experts'
feedback=f"""Parent is 023 and prior candidate 024, which changed only attention communication.
The uninstrumented API training burst has an original-binary fivefold target of {budget:.2f} ms.
Warm training prefill alone uses {clock['prefill_ms']:.2f} ms; experts take {clock['exclusive_ms']['experts']:.2f} ms.
There are also {clock['decode_rounds']} target decode rounds. Address executed expert work. Four streams are present. Correct destination and source addresses are distinct for packed inputs; callers own per-request output buffers. sc variables and k kernel handles in prompt use distinct layouts from decode, which cannot be substituted. Do not change tile sizes without matching kernel support, omit work, reorder floating-point accumulation or map multiple CUDA warps to the same data. You may use existing CUDA stream scheduling, arithmetic-preserving metadata or buffer-layout improvements. Use actual fields in the provided code. Reject singleton-only / already-no-op fast paths. State what would have to change outside this stage for 5x; avoid projecting unmeasured speedups. Return literal code excerpts with exact whitespace."""
cfg=read("domains/spark/engine-config.json")
with pair_lock():
    preflight(cfg)
    propose_patch(cfg,r/'warm/train/profile.json',r/'parent-src',r/'next-proposal',feedback,previous=r/'api',target='grouped-prefill-hotspot')
