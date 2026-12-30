import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-011/workloads.json').read_text())
def task(label,prompt,answer,check='numbers'):
 return dict(id=label,prompt=prompt,expected=answer,check=check,max_tokens=192)
d['regression']=[
 task('q12-label','Label JM-834 refers to the blank vial. Label CB-405 refers to the control vial. Return only the control label.','CB-405','exact'),
 task('q12-order','Sort the detector readings 538, 709 and 471 in ascending order. Return only the three comma-separated numbers.',[471,538,709]),
 task('q12-copy','Copy the status line between the quotation marks verbatim, without quotation marks or an introduction: "The sample was weighed twice before the evening shift began."','The sample was weighed twice before the evening shift began.','exact'),
 task('q12-even','List the even integers from 380 through 408 inclusive, in ascending order. Output only numbers separated by commas.',list(range(380,409,2)))]
d['validation']=[
 task('v12-trials','List the integers from 281 through 300 inclusive, in ascending order. Output only comma-separated numbers.',list(range(281,301))),
 task('v12-transcript','Return the following entry exactly as written, without the leading label. Entry: The second valve remained closed while the technician recorded the pressure at the inlet and the temperature at the outlet.','The second valve remained closed while the technician recorded the pressure at the inlet and the temperature at the outlet.','exact'),
 task('v12-rank','The optical readings in arrival order were 865, 642, and 782. Output only these readings in descending order.',[865,782,642]),
 task('v12-probe','The afternoon survey repeated the same checks at each station. '*21+'The three final probe readings were 752, 648 and 837. Report these readings in collection order. Output only comma-separated numbers.',[752,648,837])]
d['test']=[
 task('t12-seq','Write the even integers from 514 to 550 inclusive in increasing order. Respond only with the numbers, separated by commas.',list(range(514,551,2))),
 task('t12-quotes','Transcribe the sentence inside quotation marks exactly. Output the sentence alone without quotation marks. "After the third measurement, the operator removed the copper plate, cleaned the contact surface, and repeated the calibration at room temperature."','After the third measurement, the operator removed the copper plate, cleaned the contact surface, and repeated the calibration at room temperature.','exact'),
 task('t12-label','The first run used reagent HL-92, the second used ZT-36 and the third used NE-48. Return only the label of the second reagent.','ZT-36','exact'),
 task('t12-sorted','For each sensor, the recording team inspected the calibration marks. '*20+'Final sensor readings were 715, 579, 822 and 654. Return all four in ascending order. Output only numbers separated by commas.',[579,654,715,822])]
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
