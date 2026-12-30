"""Apply the reviewed 022 gather edit to the complete 011 adaptive-draft sources."""
import hashlib, json, subprocess, tempfile
from pathlib import Path
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json

r=Path(__file__).parent
up=Path("runs/spark-code-001/upstream")
parent=Path("runs/spark-code-011/service")
edit=Path("runs/spark-code-022/edit")
def read(p):return json.loads(p.read_text())
meta=read(parent/"proposal.json")
assert hashlib.sha256((parent/"candidate.patch").read_bytes()).hexdigest()==meta["patch_sha256"]
child=read(edit/"proposal.json")
with tempfile.TemporaryDirectory() as root:
    tree=Path(root)
    for name,digest in meta["source_files"].items():
        source=(up/name).read_bytes()
        assert hashlib.sha256(source).hexdigest()==digest
        dest=tree/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source)
    subprocess.run(["/usr/bin/git","apply","-"],input=(parent/"candidate.patch").read_bytes(),cwd=tree,check=True)
    child["source_sha256"]=hashlib.sha256((tree/child["file"]).read_bytes()).hexdigest()
child.update(phase="grouped-gather-adaptive-draft",hypothesis="Test whether wider adaptive neural draft verification adds goodput to promoted grouped NCCL prefill.")
out=r/"edit";out.mkdir()
(out/"candidate.patch").write_bytes((edit/"candidate.patch").read_bytes())
write_json(out/"proposal.json",child)
compose_patch(parent,out,up,r/"service")
