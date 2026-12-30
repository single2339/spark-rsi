from pathlib import Path
import json
from spark_rsi.evolve import write_json
p=Path(__file__).parent
d=json.loads(Path('runs/spark-code-010/workloads.json').read_text())
def task(id,prompt,expected,check='numbers'):
    return dict(id=id,prompt=prompt,expected=expected,check=check,max_tokens=192)
d['regression']=[
task('q11-code','The rig number is VQ-785 and the bench number is HW-016. Return only the rig number.','VQ-785','exact'),
task('q11-seq','List the odd integers from 351 to 375 inclusive in ascending order. Output only comma-separated numbers.',list(range(351,376,2))),
task('q11-mass','Three readings were 417, 307 and 289. Output them from smallest to largest, separated by commas.',[289,307,417]),
task('q11-log','These observations were logged before the final control reading. '*24+'The final control readings were 686, 471 and 425. Copy the three final values in order, separated by commas.',[686,471,425])]
d['validation']=[
task('v11-seq','List the even integers from 436 to 468 inclusive. Use ascending order, separate by commas, and output only numbers.',list(range(436,469,2))),
task('v11-sort','The vessel temperatures in kelvin were 381, 299, and 312. Sort the temperatures from coldest to hottest. Respond with comma-separated numbers.',[299,312,381]),
task('v11-code','Three expeditions were labeled AB-27, KM-56 and FN-31 in launch order. Output only the label of the last expedition.','FN-31','exact'),
task('v11-read','The technician used the same instrument at each checkpoint. '*22+'The last four readings were 571, 433, 621 and 592. Return those four values in the recorded order. Output numbers only.',[571,433,621,592])]
write_json(p/'workloads.json',d)
