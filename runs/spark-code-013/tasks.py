import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-012/workloads.json').read_text())
def item(id,prompt,answer):
 return dict(id=id,prompt=prompt,expected=answer,check='exact' if isinstance(answer,str) else 'numbers',max_tokens=192)
d['regression']=[
 item('g13-color','A green vial carries sticker LA-642. A red vial carries sticker SC-174. Output only the sticker on the red vial.','SC-174'),
 item('g13-order','Sort the readings 779, 384 and 521 from smallest to largest. Return only the comma-separated numbers.',[384,521,779]),
 item('g13-even','Write the even numbers from 192 to 212 inclusive in ascending order. Use only comma-separated numbers.',list(range(192,213,2))),
 item('g13-line','Copy the quoted sentence exactly. Omit the quotes. "The probe touched the base twice before the signal stabilized."','The probe touched the base twice before the signal stabilized.')]
d['validation']=[
 item('v13-series','List the consecutive integers from 343 through 362. Include both endpoints. Use only comma-separated numbers.',list(range(343,363))),
 item('v13-line','Transcribe the following sentence exactly, returning only the sentence. The new pump ran quietly while the team watched the pressure increase across the second filter.','The new pump ran quietly while the team watched the pressure increase across the second filter.'),
 item('v13-rank','Four recorded counts were 594, 702, 588 and 670. Return only the counts in descending order.',[702,670,594,588]),
 item('v13-long','The team checked the scale before recording each observation. '*23+'The reference sample used tag MT-439. The comparison sample used tag JN-721. Return only the tag of the reference sample.','MT-439')]
d['test']=[
 item('t13-series','List every odd integer from 725 through 761 inclusive. Return the numbers in increasing order, separated by commas, with no other text.',list(range(725,762,2))),
 item('t13-line','Copy this sentence verbatim and output just the sentence. Two assistants inspected the inside of the chamber before securing the glass cover and recording the final reading.','Two assistants inspected the inside of the chamber before securing the glass cover and recording the final reading.'),
 item('t13-label','Specimen A was assigned to tray HJ-68, specimen B to tray PL-39, and specimen C to tray XF-27. Return only the tray label for specimen B.','PL-39'),
 item('t13-long','The temperature probe remained below the surface throughout the observation. '*20+'The observer recorded 718, 436, 590 and 807 at the last station. Return those four numbers in ascending order. Use only comma-separated numbers.',[436,590,718,807])]
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
