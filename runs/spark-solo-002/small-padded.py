from pathlib import Path
import difflib,hashlib,json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
dest=r/'SMALL_PADDED';dest.mkdir(exist_ok=True)
up=Path('runs/spark-code-001/upstream')
parent=Path('runs/spark-code-038/parent-source')
meta=json.loads((r/'SMALL_BLOCK/proposal.json').read_text())
import tempfile,subprocess
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n in meta['source_files']:
        a=root/n;a.parent.mkdir(parents=True,exist_ok=True);a.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],input=(r/'SMALL_BLOCK/candidate.patch').read_bytes(),cwd=root,check=True)
    f=root/'zig/src/families/dsv41/model.zig'
    f.write_text(f.read_text().replace('rsi solo SMALL_BLOCK','rsi solo SMALL_PADDED'))
    f=root/'zig/src/families/dsv41/draft.zig'
    key='            if (dr.n == 8 and ne == 128 and R != 5'
    assert f.read_text().count(key)==1
    f.write_text(f.read_text().replace(key,'''            if (dr.n == 3 and R == 3 and ne == 128) {
                // Reuse the installed row projection. Only the first R rows feed the router.
                kc = try tri_norm.rowmmGate(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, 5, c.hidden, ne);
            } else if (dr.n == 8 and ne == 128 and R != 5'''))
    for base,name in ((up,'candidate.patch'),(parent,'increment.patch')):
        patch=''.join(''.join(difflib.unified_diff((base/n).read_text().splitlines(True),(root/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(meta['source_files'])).encode()
        (dest/name).write_bytes(patch)
    write_json(dest/'proposal.json',{**meta,'target':'SMALL_PADDED','patch_sha256':hashlib.sha256((dest/'candidate.patch').read_bytes()).hexdigest()})
