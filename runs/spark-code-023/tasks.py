from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
previous=json.loads(Path("runs/spark-code-022/workloads.json").read_text())
def task(key,prompt,expected):
    return dict(id="r23-"+key,prompt=prompt,expected=expected,max_tokens=128,check="exact" if isinstance(expected,str) else "json")

splits=dict(train=previous["train"],regression=previous["regression"],validation=[
    task("v-lot","Trials by lot: zinc 17, lime 13, plum 19 minutes. Output ONLY the ordered JSON array of lot names from fastest to slowest. No Markdown or explanation.",["lime","zinc","plum"]),
    task("v-sensor","Field notes: The sensor stayed dry. Rain began after the lid shifted. Two hours later the sensor was replaced. Which sentence explains how exposure began? Copy that full sentence exactly, including its period. Return only the sentence.","Rain began after the lid shifted."),
    task("v-control","Samples U, V, W have (pressure, speed) equal to (9,3), (9,5), (7,3). Which two isolate the effect of speed? Output ONLY a JSON array of their labels in alphabetical order. No Markdown or explanation.",["U","V"]),
    task("v-delta","An assay reports 14 and 23 counts before exposure and 18 and 30 counts afterward, respectively. Output ONLY the two increases as a JSON array of integers in the same order. No calculations or Markdown.",[4,7])],
    test=[
    task("t-order","A recorder measured latencies in ms: fern 22, ash 17, elm 31, moss 19. Output ONLY a JSON array of the names of the two fastest, fastest first. No Markdown or explanation.",["ash","moss"]),
    task("t-extract","Instrument log: The baseline rose overnight. After the filter was replaced, the baseline fell. The instrument was sealed at noon. Copy exactly the complete sentence reporting an intervention and its result. Return only that sentence with its punctuation.","After the filter was replaced, the baseline fell."),
    task("t-trial","A study compares cells A (steel, cold), B (glass, cold), C (glass, hot). Which two isolate temperature with material held fixed? Output ONLY a JSON array of their labels in alphabetical order. No Markdown or explanation.",["B","C"]),
    task("t-count","Sequence of measured sample counts: 7, 11, 15. A second run reports 9, 14, 19. Subtract the first run from the second, position by position. Output ONLY the three integer differences as a JSON array. No calculations or Markdown.",[2,3,4])])
write_json(r/"workloads.json",splits)
