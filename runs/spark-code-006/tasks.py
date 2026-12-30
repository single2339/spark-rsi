import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-005/workloads.json').read_text())
def q(id,p,e,t):
 return dict(id=id,prompt=p,expected=e,check=t,max_tokens=192)
d['regression']=[
 q('q6-tag','The specimen ID is HA-027. The drawer label is SM-915. Return only the specimen ID.','HA-027','exact'),
 q('q6-series','Write the odd integers from 71 through 99 in ascending order. Separate with commas and return only the numbers.',list(range(71,100,2)),'numbers'),
 q('q6-rows','In the trial registry, observations were arm A: 47, arm B: 92, arm C: 68. Copy these counts in their original order, separated by commas. Output only the numbers.',[47,92,68],'numbers'),
 q('q6-long','Two separate instruments measured ambient pressure during the calibration run. '*18+'The final sensor readings, in time order, were 871, 895 and 867. Print just these three readings in time order separated by commas.',[871,895,867],'numbers')]
d['validation']=[
 q('v6-even','List the even integers from 1042 to 1072 inclusive in increasing order, separated by commas. Output only numbers.',list(range(1042,1073,2)),'numbers'),
 q('v6-abstract','The abstract reports that the control group included 43 participants and the treatment group included 37 participants. Output the two sample sizes as control then treatment, separated by a comma. No words.',[43,37],'numbers'),
 q('v6-name','Study labels in chronological order were UL-22, ZX-18, and EV-04. Return only the latest label.','EV-04','exact'),
 q('v6-desc','Sort 313, 177, 403, 299, 88, 136 in descending order. Return only the numbers separated by commas.',[403,313,299,177,136,88],'numbers')]
d['test']=[
 q('t6-odd','Give just the odd integers from 115 through 143 in ascending order, separated by commas.',list(range(115,144,2)),'numbers'),
 q('t6-time','The microscope log gives integration times of 97 ms, 12 ms, 36 ms, and 71 ms. List only the four numerical values from shortest to longest, comma separated.',[12,36,71,97],'numbers'),
 q('t6-clone','The three clone identifiers were D9-K, R2-Q, and P4-S. Output just the second identifier.','R2-Q','exact'),
 q('t6-table','Six replicate measurements in collection order: 31, 46, 59, 27, 42, 63. Return only the first, third and fifth measurements in that order, separated by commas.',[31,59,42],'numbers')]
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
