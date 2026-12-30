from pathlib import Path
import json
r=Path(__file__).parent
orig=json.loads(Path('runs/spark-code-014/workloads.json').read_text())
d={k:orig[k] for k in ('train','smoke')}
def item(id,prompt,answer):
 return dict(id=id,prompt=prompt,expected=answer,check='exact' if isinstance(answer,str) else 'numbers',max_tokens=192)
d['regression']=[
 item('q15-label','The blank was stored in BN-482, the sample in LK-723, and the control in PG-506. Return only the control code.','PG-506'),
 item('q15-range','List all even integers from 682 through 704 inclusive. Use only the numbers in ascending order separated by commas.',list(range(682,705,2))),
 item('q15-copy','Transcribe exactly the text after the colon: The technician lowered the sensor and closed the cover.','The technician lowered the sensor and closed the cover.'),
 item('q15-rank','The indices are 363, 291 and 427. Return them in descending order. Output comma-separated numbers only.',[427,363,291])]
d['validation']=[
 item('v15-odds','Report the odd integers from 273 through 313 inclusive in increasing order. Return only comma-separated numbers.',list(range(273,314,2))),
 item('v15-quote','Transcribe this note exactly, without any introduction: The analyst checked the pressure at each port before opening the return valve and recording the time in the log.','The analyst checked the pressure at each port before opening the return valve and recording the time in the log.'),
 item('v15-order','Four volume readings arrived in the order 627, 494, 765, 583. Sort all four in ascending order. Return only comma-separated values.',[494,583,627,765]),
 item('v15-long','Every survey ended with a visual inspection of the sample chamber. '*20+'The chamber used during the final survey was XH-391. The backup chamber was WY-825. Return only the code of the chamber actually used.','XH-391')]
d['test']=[
 item('t15-series','List the even integers from 318 through 360 inclusive, smallest first. Return only comma-separated integers.',list(range(318,361,2))),
 item('t15-note','Copy the following sentence exactly and return nothing else. The sampling team moved the gauge to the upstream station, marked the location on the map, and measured the flow before noon.','The sampling team moved the gauge to the upstream station, marked the location on the map, and measured the flow before noon.'),
 item('t15-code','The working calibrator is DF-58, the spare is JT-24, and the discarded one is XL-76. Return only the code for the spare.','JT-24'),
 item('t15-long','The surveyor checked the reference marks before each pressure reading. '*21+'Four readings from the last inspection were 492, 864, 713 and 658. Return these values largest first. Output comma-separated numbers only.',[864,713,658,492])]
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
