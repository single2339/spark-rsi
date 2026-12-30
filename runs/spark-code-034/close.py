"""Check that the reported samples and restored binaries belong to this experiment."""
import json
from pathlib import Path

from spark_rsi.evolve import write_json

root = Path(__file__).parent
def read(path):
    return json.loads(path.read_text())

original = read(root.with_name('spark-code-023') / 'build/builds.json')['original']
health = {}
for tx_path in sorted(root.rglob('engine-transaction.json')):
    tx = read(tx_path)
    live = read(tx_path.parent / 'final-health.json')
    assert tx['phase'] == 'restored' and live['health']['status'] == 'ok' and not live['health']['warming']
    for host, role in tx['nodes']:
        node = live['nodes'][host]
        assert node['lease_released'] and node['running'] and node['pid1_sha256'] == original[role]
    health[str(tx_path.parent.relative_to(root))] = live['time']
assert len(health) == 7

service = {}
selection = read(root / 'selection.json')
for split in ('train', 'independent'):
    data = selection['data'][split]
    assert data['clean_answers'] == data['natural_eos'] == 44 and data['negative_control_pass']
    expert = read(root / 'expert' / split / 'result.json')
    assert expert['clean_answers'] == expert['clean_eos'] == 52 and expert['negative_control_pass']
    service[split] = read(root / ('service-' + split) / 'result.json')
    assert service[split]['correct_per_arm'] == 16
write_json(root / 'final.json', dict(reference='023', deployed='original', service=service,
          train_budget_ms=service['train']['original_5x_budget_ms'], diagnostic_only=True, rollback=health))
