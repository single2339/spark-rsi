"""Check exact same-offset trellis blocks on physically installed expert shards."""
import json,runpy,subprocess,shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
ref=runpy.run_path('runs/spark-code-030/expert-budget.py');sizes=ref['sizes']
def active(round_):
    return {li:sorted({e for row in picks for e in row}) for li,picks in round_[1].items()}
sets=[active(x) for x in ref['rounds']]
weights=[sum(sizes[l][e] for l,es in d.items() for e in es) for d in sets]
wave=max(range(len(weights)),key=weights.__getitem__)
protocol=dict(archive='008/route-identity: training, matched two ranks',wave=wave,rows=len(ref['rounds'][wave][0]),weights_bytes=weights[wave],active=sets[wave],full_layers=[0,13,26,39],sample='remaining 36 layers: first 4096 bytes of each 256KiB band of every selected projection. Byte-exact cross-expert equality at identical offset within a projection. Buffer per band 256KiB per active matrix.',blocks=[32,128])
write_json(r/'duplicate-protocol.json',protocol)
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
remote=(r/'duplicate-rank.py').read_text()
def check(rank):
    code='rank='+str(rank)+'\nprotocol='+repr(protocol)+'\n'+remote
    return json.loads(subprocess.check_output(['/usr/bin/ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',cfg['hosts'][rank],'python3 -'],input=code,text=True))
with pair_lock():
    preflight(cfg)
    with ThreadPoolExecutor(2) as pool: out=list(pool.map(check,range(2)))
    preflight(cfg)
assert all(x['native_bytes']==weights[wave] for x in out)
write_json(r/'duplicates.json',out)
print(wave,weights[wave],[(x['scanned'],x['equal32_bytes'],x['equal128_bytes']) for x in out])
