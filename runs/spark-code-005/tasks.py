import json
from pathlib import Path
r=Path(__file__).parent
tasks=json.loads(Path('runs/spark-code-003/workloads-r2.json').read_text())
def q(id,p,e,t):
 return dict(id=id,prompt=p,expected=e,check=t,max_tokens=192)
def inventory(labels,values):
 return 'Inventory log. '+' '.join(f'The count for component {name} was {val}.' for name,val in zip(labels,values))+' List the integer counts in the order listed, separated by commas. Output only the numbers. No labels or explanation.'
tasks['validation']=[
 q('v5-report','The daily report lists minimum temperatures of 14, 11, 16 and 8 degrees. Return just the two lowest numbers in ascending order as a JSON array.',[8,11],'json'),
 q('v5-even','Write all even integers from 714 to 740 inclusive in increasing order. Separate them with commas. No explanation.',list(range(714,741,2)),'numbers'),
 q('v5-inventory',inventory(['violet','copper','silver','amber'],[13,41,8,29]),[13,41,8,29],'numbers'),
 q('v5-field','The lab log records room=K7, sample=R-49, and shelf=14. Give only the sample identifier.','R-49','exact')]
tasks['test']=[
 q('t5-series','Give the multiples of three from 318 to 354 inclusive, in increasing order, separated by commas. Write only the numbers.',list(range(318,355,3)),'numbers'),
 q('t5-station','Station Z clocks were checked in order at 06:41, 09:32 and 13:08. Return only a JSON array of these three time strings in their original order.',['06:41','09:32','13:08'],'json'),
 q('t5-observation',inventory(['basalt','slate','chalk','mica','quartz'],[64,12,39,17,51]),[64,12,39,17,51],'numbers'),
 q('t5-tag','Print only the identifier between the angle brackets, preserving punctuation and capitalization. <MX9-47B>','MX9-47B','exact')]
tasks['regression']=[
 q('r5-capital','A technician marked ports with blue, amber, and green in that order. Return only the second color in uppercase.','AMBER','exact'),
 q('r5-id','List just the odd integers from 931 through 953 inclusive in ascending order. Use commas.',list(range(931,954,2)),'numbers'),
 q('r5-count',inventory(['noon','dusk','dawn'],[17,43,22]),[17,43,22],'numbers'),
 q('r5-long','The log uses metres and seconds. '*40+'The final record has duration 17 seconds and length 49 metres. Return only a JSON array containing duration followed by length.',[17,49],'json')]
(r/'workloads.json').write_text(json.dumps(tasks,indent=2)+'\n')
