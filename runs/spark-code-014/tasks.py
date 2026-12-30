import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-013/workloads.json').read_text())
def item(id,prompt,answer):return dict(id=id,prompt=prompt,expected=answer,check='exact' if isinstance(answer,str) else 'numbers',max_tokens=192)
d['regression']=[
 item('q14-min','The peak signals from three channels are 371, 528 and 264. Return only the smallest value.',[264]),
 item('q14-line','Copy exactly, without any introduction: The technician rotated the prism and locked the clamp.','The technician rotated the prism and locked the clamp.'),
 item('q14-id','The filter tray is RN-513. The mirror tray is KT-784. Return only the mirror tray code.','KT-784'),
 item('q14-ints','List all integers from 407 through 422 inclusive in increasing order. Use only numbers separated by commas.',list(range(407,423)))]
d['validation']=[
 item('v14-ints','List all odd numbers from 845 through 881 inclusive in ascending order. Output only comma-separated numbers.',list(range(845,882,2))),
 item('v14-line','Transcribe the text after the colon exactly: The new reference sample sat on the center shelf while the assistant inspected the seal on the collection tube.','The new reference sample sat on the center shelf while the assistant inspected the seal on the collection tube.'),
 item('v14-rank','The sample counts were 756, 611, 843 and 689. Report all four in increasing order. Use only comma-separated numbers.',[611,689,756,843]),
 item('v14-long','The assistant cleaned the instrument after each set of measurements. '*21+'The check standard carries label JY-518 and the blank carries label MA-746. Give only the check standard label.','JY-518')]
d['test']=[
 item('t14-ints','List all integers from 412 through 432 inclusive in ascending order. Return only the comma-separated numbers.',list(range(412,433))),
 item('t14-line','Repeat the following field observation exactly, with no introduction. After the storm, both observers measured the depth at the south pier and checked the reading against the marks on the wooden post.','After the storm, both observers measured the depth at the south pier and checked the reading against the marks on the wooden post.'),
 item('t14-tag','Three test records refer to vessels PN-21, DB-64, and CR-37, in that order. Output only the identifier of the third vessel.','CR-37'),
 item('t14-long','Each inspection included a check of the reference line on the sensor. '*20+'At the final station the recorded values were 529, 718, 632 and 875. Return these four values in descending order. Output only comma-separated numbers.',[875,718,632,529])]
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
