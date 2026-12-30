import difflib,runpy
from pathlib import Path
r=Path(__file__).parent
member=runpy.run_path(str(r.parent/'prepare.py'))
phase=runpy.run_path(str(r.parent.parent/'phases/prepare.py'))
src=phase['s'].copy()
for n in (member['e'],member['rd']): src[n]=member['states'][n]
up=member['up']
(r/'gate.cu').write_bytes((r.parent.parent/'phases/gate.cu').read_bytes())
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in src.items()))
