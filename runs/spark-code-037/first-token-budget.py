"""Bound a decode-only change using ordinary service time to first content."""
import json
from pathlib import Path
from statistics import mean
from spark_rsi.evolve import write_json

root = Path(__file__).parent
original = root.with_name('spark-code-034') / 'service-train'
parent = root / 'api/train'

def measure(folder):
    batches = []
    for i in range(4):
        sample = json.loads((folder / f'{i}-baseline.json').read_text())
        assert not sample['faults'] and all(row['ok'] for row in sample['rows'])
        assert 'common arrival time' in sample['protocol'] and len(sample['rows']) == 4
        batches.append(dict(
            ids=[row['id'] for row in sample['rows']],
            tokens={row['id']:row['engine']['token_sha'] for row in sample['rows']},
            ttft_ms=max(row['ttft_s'] for row in sample['rows']) * 1000,
            elapsed_ms=sample['metrics']['elapsed_s'] * 1000))
    return batches

ref, current = measure(original), measure(parent)
assert all(b['ids']==ref[0]['ids'] and b['tokens']==ref[0]['tokens'] for b in ref + current)
original_ms = mean(b['elapsed_ms'] for b in ref)
first_ms = mean(b['ttft_ms'] for b in current)
write_json(root / 'first-token-budget.json', dict(
    scope='Same four training prompts, historical original vs fresh 035, different sessions. Each TTFT measured from the common FIFO admission to first nonempty streamed content.',
    original_batch_ms=original_ms, fivefold_budget_ms=original_ms / 5,
    parent_last_first_content_ms=[b['ttft_ms'] for b in current],
    mean_last_first_content_ms=first_ms,
    max_ratio_if_current_first_content_timing_is_unchanged=original_ms/first_ms,
    min_ms_to_remove_before_all_first_content=first_ms-original_ms/5))
