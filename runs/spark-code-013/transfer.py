"""Fixed held-out prompts with different route densities. Run original first on both ranks."""
import sys,subprocess,json
from pathlib import Path
from spark_rsi.engine_code import phase_profile,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def task(id,prompt):return dict(id=id,prompt=prompt,max_tokens=192)
qs=[
 task('s13-inventory','The instrument inventory lists a balance in room 402, a colorimeter in room 417, a centrifuge in room 431 and a spectrometer in room 456. Give the room number for the centrifuge. Return the number alone.'),
 task('s13-observation','Transcribe this observation exactly, with no introduction: The grey powder settled after the third rinse, and the liquid above the sediment became clear.'),
 task('s13-sort','In an optics experiment the sample identifiers were 74, 38, 95, 62 and 19. List those identifiers from smallest to largest. Output only the comma-separated numbers.'),
 task('s13-series','The archive labels each sheet with consecutive integers. Its last box starts at 632 and ends at 647 inclusive. Output every sheet number in that box in increasing order, separated by commas.')]
write_json(r/'transfer-prompts.json',qs)
if __name__=='__main__':
    cfg=read('domains/spark/engine-config.json')
    for name,build in [('transfer-baseline',Path('runs/spark-code-009/trace-build.json')),('transfer',r/'trace-final.json')]:
        try:
            with pair_lock():phase_profile(cfg,qs,read('runs/spark-code-012/profile.json'),r/name,read(build)['sha256'],expert_markers=False)
        finally:
            if (r/name/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-013/'+name],check=True)
