import json
from pathlib import Path
r=Path(__file__).parent
def task(id,prompt,expected,check='numbers'):
    return dict(id=id,prompt=prompt,expected=expected,check=check,max_tokens=192)
# Fresh independent sets, fixed before any candidate endpoint evaluation.
d=json.loads(Path('runs/spark-code-008/workloads.json').read_text())
d['regression']=[
 task('q9-batch','In the sample registry, the batch ID is RX-120 and the aliquot ID is JK-551. Return only the batch ID.','RX-120','exact'),
 task('q9-even','List the even integers from 276 through 300 in ascending order, separated by commas. Output numbers only.',list(range(276,301,2))),
 task('q9-ranks','Three calibration offsets in sensor order were 63, 14 and 59. Return the offsets in ascending order. Output only comma-separated numbers.',[14,59,63]),
 task('q9-site','During the observation period, two teams measured light at different sites. '*18+'The last three readings at site A were 736, 801 and 774. Return these three readings in collection order. Output only numbers separated by commas.',[736,801,774])]
d['validation']=[
 task('v9-even','List the even integers from 612 through 644 inclusive, in ascending order. Separate with commas, and output only numbers.',list(range(612,645,2))),
 task('v9-min','Specimens A, B, and C weighed 412 mg, 379 mg, and 388 mg. Return the three weights in increasing order. Output only comma-separated numbers.',[379,388,412]),
 task('v9-label','Archived samples were labeled HJ-52, PL-19, and CZ-76 in chronological order. Output only the oldest sample label.','HJ-52','exact'),
 task('v9-input','During the materials survey, the six pulse frequencies were 17, 39, 51, 23, 71, and 12 Hz in measurement order. Return the second, fourth and sixth frequencies. Output only comma-separated numbers.',[39,23,12])]
d['test']=[
 task('t9-odd','List the odd integers from 345 through 371 inclusive in ascending order. Give only the numbers separated by commas.',list(range(345,372,2))),
 task('t9-contrasts','The blue cohort contains 19 subjects and the green cohort contains 24. Return the group sizes in green then blue order. Output only comma-separated numbers.',[24,19]),
 task('t9-id','For a repeat measurement the specimen key is CJ-817 and the protocol key is GG-349. Return only the protocol key.','GG-349','exact'),
 task('t9-four','Sensor values recorded from north to south are 42, 64, 38, 57. Return those four values from south to north. Output only numbers separated by commas.',[57,38,64,42])]
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
