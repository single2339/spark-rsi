"""Exercise the shipped fallback and optional two-ring AIO on real Engram tables, after all timed HTTP comparisons."""
import hashlib,json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');manifest=read(r/'replay-build.json');work=manifest['work']
assert work.startswith('.local/state/spark-rsi/engram-check-') and len(work.split('-')[-1])==32
# Twelve columns per rank, hence 42 and 43 positions straddle the fast-path guard.
# The 215- and 230-position inputs straddle two-ring dispatch when many addresses are repeated vs distinct.
prompts=[[42]*n for n in (1,42,43,215)] + [list(range(450,680))]
def probe(item):
    rank,host=item
    ssh=['/usr/bin/ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',host]
    subprocess.run(ssh+[f'cat > {work}/edges.json'],input=json.dumps(prompts).encode(),check=True)
    image=subprocess.check_output(ssh+["docker inspect -f '{{.Image}}' dsv41-1017-exl3-tf"],text=True).strip()
    assert subprocess.check_output(ssh+[f'sha256sum {work}/probe'],text=True).split()[0]==manifest['binary']
    results=[]
    for lanes in (1,2):
        cmd=(f'docker run --rm --network none --memory 1g --volumes-from dsv41-1017-exl3-tf:ro -v "$HOME/{work}:/work:ro" '
             f'--entrypoint /work/probe {image} {rank} /work/edges.json'+(' two' if lanes==2 else '')+' 2>&1')
        log=subprocess.check_output(ssh+[cmd],text=True)
        samples=[json.loads(l) for l in log.splitlines() if l.startswith('{')]
        assert len(samples)==18 and all(s['checked']==samples[0]['checked'] for s in samples)
        results.append(dict(rings=lanes,checks=18,bytes_each=samples[0]['checked'],native_reads=samples[0]['aio_reads'],candidate_reads=samples[1]['aio_reads']))
    return results
with pair_lock():
    preflight(cfg)
    with ThreadPoolExecutor(2) as pool:results=list(pool.map(probe,enumerate(cfg['hosts'])))
    h=preflight(cfg)
write_json(r/'reader-edges.json',dict(input_lengths=list(map(len,prompts)),ranks=results,restored_health=h['health']['status']))
