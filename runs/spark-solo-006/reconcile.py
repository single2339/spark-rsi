"""Apply the preregistered independent gate, even for a negative development screen."""
import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
d=json.loads((r/'decision.json').read_text())
a,b=[d['scores'][k] for k in 'AB']
d['qualified']=d['quality'] and b['tps']>a['tps'] and b['per_round']>a['per_round']
write_json(r/'decision.json',d)
