from pathlib import Path
import json
r=Path(__file__).parent
def load(p):return json.loads(Path(p).read_text())
def task(id,prompt,expected):
    return {'id':'r22-'+id,'prompt':prompt,'max_tokens':128,'check':'json' if isinstance(expected,(list,dict)) else 'exact','expected':expected}
d={'train':load('runs/spark-code-020/workloads.json')['train'],
   'regression':load('runs/spark-code-021/research.json'),
   'validation':[
       task('v-delta','In a paired trial the baseline read 125 MB and the candidate read 100 MB. In a second trial the two values were 200 and 150 MB. Calculate the two percentage reductions. Output ONLY a JSON array of integers in trial order. No calculations, explanations, units, or Markdown.',[20,25]),
       task('v-quote','Three field notes were recorded. A: Rain delayed the inspection. B: The reference clock drifted after warming. C: Inspection resumed before noon. Quote the entire sentence about clock drift verbatim, with the period, without the note label.','The reference clock drifted after warming.'),
       task('v-order','Three runs had median latency: amber 71 ms, indigo 46 ms, cedar 58 ms. Return only the run names from lowest to highest latency as a JSON array of strings.',['indigo','cedar','amber']),
       task('v-match','Sample P used solvent W and 5 bar, Q used solvent W and 8 bar, R used solvent Z and 8 bar, and S used solvent V and 9 bar. Which two runs isolate the solvent at constant pressure? Return only their labels as a JSON array in alphabetical order.',['Q','R'])],
   'test':[
       task('t-rate','A lab ran three workloads. Their pairs (completed jobs, elapsed seconds) were (72,12), (81,9), and (96,8). Compute the three integer throughputs in jobs per second. Output ONLY the JSON array in trial order. No calculations, explanation, units, or Markdown.',[6,9,12]),
       task('t-evidence','Sensor log: The probe was stable in still air. A transient spike occurred when the inlet valve opened. After the valve closed, readings stabilized. Copy the complete sentence identifying the spike and its trigger, including its final period. Return only that sentence.','A transient spike occurred when the inlet valve opened.'),
       task('t-stat','In a repeatability test the run durations in seconds were 7, 12, 9, 10, 8. Output ONLY one JSON object with integer fields minimum, median, and maximum. No Markdown or code fences.',{'minimum':7,'median':9,'maximum':12}),
       task('t-transfer','Cooling protocols K, L, M and N reached equilibrium in 18, 27, 14 and 22 minutes. Which protocols took less than 20 minutes? Return only their labels as a JSON array, fastest first.',['M','K'])]}
assert len({t['prompt'] for group in d.values() for t in group})==16
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
