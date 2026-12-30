"""Characterize prefill cost and legal request-local copy spans on the train set only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import time
from spark_rsi.bench import http_json, preflight, request_task
from spark_rsi.engine_code import pair_lock

out = Path(__file__).parent
cfg = json.loads(Path('domains/spark/engine-config.json').read_text())
tasks = json.loads(Path('runs/spark-code-002/workloads.json').read_text())['train']
prof = json.loads(Path('runs/spark-code-002/phases/profile.json').read_text())['head']
replies = {r['name']: r for r in prof if 'reply' in r}
reference = json.loads(Path('runs/spark-code-002/experiment/train/0-baseline.json').read_text())
refs = {row['id']: row for row in reference['rows']}

def diagnostic():
    spans = {}
    for t in tasks:
        body = {'model': cfg['model'], 'messages': [{'role':'user','content':t['prompt']}],
                'add_generation_prompt':True,'chat_template_kwargs':{'thinking':False}}
        with http_json(cfg['endpoint']+'/tokenize', body) as response:
            prompt = json.load(response)['tokens']
        r = replies[t['id']]
        assert len(prompt)==refs[t['id']]['usage']['prompt_tokens'] and r['token_sha']==refs[t['id']]['engine']['token_sha']
        reply = r['reply']
        counts = {'positions':len(reply)-1, 'matches_8':0, 'correct_span_over_5':0, 'max_correct_span':0}
        for j in range(1,len(reply)):
            past = prompt+reply[:j]
            # Optimistic: try every prior 8-token match and take the best continuation.
            best = 0
            ends = [end for end in range(8,len(past)) if past[end-8:end]==past[-8:]]
            for end in ends:
                k = 0
                for a,b in zip(past[end:],reply[j:]):
                    if a != b: break
                    k += 1
                best = max(k,best)
            counts['matches_8'] += bool(ends)
            counts['correct_span_over_5'] += best > 5
            counts['max_correct_span'] = max(counts['max_correct_span'],best)
        spans[t['id']] = counts
    samples = []
    def run(full):
        before = preflight(cfg)
        start = time.monotonic()
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda t:request_task(cfg, t if full else dict(t,max_tokens=1), start),tasks))
        elapsed = time.monotonic()-start
        for row in rows:
            ref = refs[row['id']]
            assert 'error' not in row and row['usage']['prompt_tokens']==ref['usage']['prompt_tokens']
            assert row['usage']['prompt_tokens_details']['cached_tokens']==ref['usage']['prompt_tokens_details']['cached_tokens']
            if full:
                assert row['ok'] and row['engine']['token_sha']==ref['engine']['token_sha']
            else:
                assert row['usage']['completion_tokens']==1 and ref['text'].startswith(row['text'])
        return {'arm':'full' if full else 'one_token','batch_seconds':elapsed,'rows':rows,'before':before}
    warmup=[run(True),run(False)]
    for i in range(4):
        for full in ([True,False] if i%2==0 else [False,True]):
            samples.append(run(full))
    (out/'diagnostics.json').write_text(json.dumps({'spans':spans,'warmup':warmup,'samples':samples},indent=2)+'\n')

with pair_lock():
    diagnostic()
