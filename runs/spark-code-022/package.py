from pathlib import Path
import difflib,hashlib,json
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
u=Path('runs/spark-code-001/upstream')
f='zig/src/families/dsv41/model.zig'
source=(Path('runs/spark-code-009/parent-src')/f).read_text()
start=source.index('            for (states) |*state| {\n                const ch = &state.ch;\n                try prompt.gather(e, ch, ch.pm, ch.gm);')
end=source.index('            }',start)+len('            }')
model=json.loads((r/'proposal.json').read_text())
edit=model['replacement'].replace('e.c.lib','e.comm.lib')
assert edit.count('api.ncclGroupStart()')==1 and edit.count('api.ncclGroupEnd()')==2 and edit.count('prompt.gather(')==1 and edit.count('prompt.endLayer(')==1
changed=source[:start]+edit+source[end:]
o=r/'edit';o.mkdir()
(o/'candidate.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),changed.splitlines(True),'a/'+f,'b/'+f)))
write_json(o/'proposal.json',dict(phase='grouped-moe-allgather',file=f,source_sha256=hashlib.sha256(source.encode()).hexdigest(),hypothesis=model['hypothesis']))
compose_patch(Path('domains/spark/patches/grouped-prefill-coalesce'),o,u,r/'service')
