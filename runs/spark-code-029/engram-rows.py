"""Count immutably addressed Engram rows within a single four-request prefill."""
import hashlib
import json
import subprocess
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

root = Path(__file__).parent
def read(path):
    return json.loads(path.read_text())

def container_file(host, expression):
    paths = {'kit': '/hf/tensorfold-dsv41/kit-abe07c7d/kit/engram.json',
             'map': '/hf/tensorfold-dsv41/ms-1e8f3/dsv41_token_map.json'}
    command = 'docker exec dsv41-1017-exl3-tf cat ' + paths[expression]
    return subprocess.check_output(['/usr/bin/ssh', '-o', 'StrictHostKeyChecking=yes', '-o', 'BatchMode=yes', host, command])

def count_rows(requests, spec, token_map, rank):
    # Column offset is constant per column. Including the column in the key is equivalent.
    sets = [set(), set()]
    individual = 0
    total = 0
    cols = (spec['ngram']-1)*spec['heads']
    assert cols == 24 and spec['layers'] == [1, 14]
    for request in requests:
        seq = [token_map[i] if i >= 0 else -1 for i in request['prompt']]
        personal = [set(), set()]
        for pos in range(len(seq)):
            toks = []
            blocked = False
            for shift in range(spec['ngram']):
                blocked |= pos < shift or seq[max(0, pos-shift)] < 0
                toks.append(token_map[spec['pad']] if blocked else seq[pos-shift])
            for layer, multipliers in enumerate(spec['multipliers']):
                rolling = 0
                for shift,tok in enumerate(toks):
                    rolling ^= (tok * multipliers[shift]) & ((1<<64)-1)
                    if shift == 0:
                        continue
                    value = rolling - (1<<64) if rolling >= (1<<63) else rolling
                    for head in range(spec['heads']):
                        col = (shift-1)*spec['heads']+head
                        if rank*cols//2 <= col < (rank+1)*cols//2:
                            key = (col,value % spec['primes'][layer][col])
                            personal[layer].add(key)
                            sets[layer].add(key)
                            total += 1
        individual += sum(map(len, personal))
    unique = sum(map(len,sets))
    return dict(prompt_tokens=sum(len(q['prompt']) for q in requests), row_lookups=total,
                unique_within_stream=individual, unique_across_streams=unique,
                repeated_within_stream=total-individual, additional_cross_stream_reuse=individual-unique,
                fraction_repeat=(total-unique)/total)

report = {}
with pair_lock():
    for rank,host in enumerate(read(Path('domains/spark/engine-config.json'))['hosts']):
        spec = container_file(host, 'kit')
        mapping = container_file(host, 'map')
        report[host] = dict(kit_sha256=hashlib.sha256(spec).hexdigest(), map_sha256=hashlib.sha256(mapping).hexdigest())
        for split in ('train','transfer'):
            requests = read(root/'trace'/(split+'-protocol.json'))['requests']
            report[host][split] = count_rows(requests,json.loads(spec),json.loads(mapping),rank)
assert len({(v['kit_sha256'],v['map_sha256']) for v in report.values()}) == 1
write_json(root/'engram-rows.json',report)
