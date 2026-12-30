from pathlib import Path
import json,subprocess,hashlib,re,tempfile,textwrap
from spark_rsi.engine_code import pair_lock,ssh
run=Path(__file__).parent
exec(compile((run/'build.py').read_text(),str(run/'build.py'),'exec'),{'__file__':str(run/'build.py'),'__name__':'__prepare__'})
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
builder=cfg['hosts'][1]
work='.local/state/spark-rsi/expert-replay-c9be9e1951cd46bc9970a22db7d269d3'
image=json.loads(Path('runs/spark-code-003/build/recipe.json').read_text())['image']
name='zig/src/families/dsv41/model.zig'
def assemble(patch):
    parts=re.split('(?=^--- a/)',patch.read_text(),flags=re.M)
    delta=next(x for x in parts if x.startswith('--- a/'+name+'\n'))
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/name;f.parent.mkdir(parents=True);f.write_bytes((Path('runs/spark-code-001/upstream')/name).read_bytes())
        subprocess.run(['git','apply','-'],cwd=tmp,input=delta.encode(),check=True)
        return f.read_bytes()
old=assemble(run/'array-syntax.patch');new=assemble(run/'trace.patch')
recipe=Path('runs/spark-code-009/build-trace.py').read_text()
start=recipe.index('    def cmd(');end=recipe.index("    cmd(builder,f'cd",start)
code=recipe[start:end]+recipe[recipe.index('    build =',end):]
with pair_lock():
    digest=ssh(builder,f'sha256sum {work}/src/{name}').split()[0]
    assert digest in [hashlib.sha256(x).hexdigest() for x in (old,new)]
    subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',builder,f'cat > {work}/src/{name}'],input=new,check=True)
    exec(textwrap.dedent(code))
