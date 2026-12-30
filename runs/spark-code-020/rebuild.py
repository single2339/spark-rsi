"""Reuse only the isolated diagnostic build directory to retain the pinned Zig build cache."""
from pathlib import Path
from spark_rsi.engine_code import ssh,pair_lock
import subprocess,json,hashlib
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
builder=cfg['hosts'][1]
work='.local/state/spark-rsi/expert-replay-522b249979b14bc6bd83396841a48354'
recipe=Path('runs/spark-code-009/build-trace.py').read_text()
a=recipe.index('    def cmd(');b=recipe.index('    build =',a)
code=recipe[a:b].split("    cmd(builder,f'cd")[0]+recipe[b:]
image=json.loads(Path('runs/spark-code-003/build/recipe.json').read_text())['image']
run=r
with pair_lock():
    for rel in ['prompt','model']:
        f='zig/src/families/dsv41/'+rel+'.zig'
        # Reset just the failed diagnostic edits in our own isolated build directory.
        b=(Path('runs/spark-code-009/parent-src')/f).read_bytes()
        subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',builder,f'cat > {work}/src/{f}'],input=b,check=True)
    block=(r/'trace.patch').read_text().split('--- a/')
    for f in ['prompt','model']:
        path='zig/src/families/dsv41/'+f+'.zig'
        import difflib
        upstream=(Path('runs/spark-code-001/upstream')/path).read_bytes()
        subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',builder,f'cat > {work}/src/{path}'],input=upstream,check=True)
        delta='--- a/'+next(s for s in block if s.startswith(path+'\n'))
        subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',builder,f'cd {work}/src && git apply -'],input=delta.encode(),check=True)
    import textwrap
    exec(textwrap.dedent(code))
