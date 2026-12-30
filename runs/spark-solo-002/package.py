import difflib,hashlib,json,sys
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
arm=sys.argv[1]
dest=r/arm
dest.mkdir(exist_ok=True)
up=Path('runs/spark-code-001/upstream')
parent=Path('runs/spark-code-038/parent-source')
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
src={n:(parent/n).read_text() for n in meta['source_files']}
before=src.copy()
def diff(base):
    return ''.join(''.join(difflib.unified_diff(base[n].splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(src)).encode()
original={n:(up/n).read_text() for n in src}
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(diff(original))==meta['patch_sha256']
n='zig/src/families/dsv41/model.zig'
if arm in ('SMALL_BLOCK','FULL_BLOCK'):
    key='        if (dr.n == 8 and steps <= 5 and tokens.len <= 4) {'
    size,limit=(3,3) if arm=='SMALL_BLOCK' else (8,5)
    new=f'''        if (dr.n == 8 and m.graphs == null and tokens.len == 1 and steps <= {limit}) {{
            const Notice = struct {{ var seen = std.atomic.Value(bool).init(false); }};
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))
                std.debug.print("rsi solo {arm} steps={{d}}\\n", .{{steps}});
            dr.n = {size};
            defer dr.n = 8;
            return dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, null);
        }}
'''
    assert src[n].count(key)==1;src[n]=src[n].replace(key,new+key)
else:
    raise ValueError(arm)
(dest/'increment.patch').write_bytes(diff(before))
patch=diff(original);(dest/'candidate.patch').write_bytes(patch)
write_json(dest/'proposal.json',{**meta,'target':arm,'source_files':{n:sha(original[n].encode()) for n in src},'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch)})
