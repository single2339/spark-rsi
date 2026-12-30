"""Secondary workload. Its results cannot promote the candidate."""
from pathlib import Path
import json, re, subprocess, sys
from spark_rsi.engine_code import CodeController, measure_grouped, pair_lock, ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json

root = Path(__file__).parent
out = root/'transcription'
def read(p):
    return json.loads(Path(p).read_text())
entries = [
    "The sample from the eastern borehole reached the laboratory at noon. The team labeled each container, measured the water temperature twice, and placed the sealed bottles in the dark storage cabinet before starting the second round of tests.",
    "During the final survey, the field crew marked three reference points along the southern wall. They repeated each measurement after sunset and entered both sets of observations in the same paper notebook.",
    "Before raising the platform, the operator checked the fasteners and recorded the position of the movable collar. After the last reading, she lowered the platform and returned the gauge to its wooden case.",
    "A thin layer of sediment remained on the bottom of the glass cylinder. After five minutes the analyst drew a small sample from the clear upper layer and transferred it to the second tube."
]
tasks = [dict(id='field-note-'+str(i+1), prompt='Copy the following field note verbatim. Return just the field note.\n'+note,
              check='exact', expected=note, max_tokens=192) for i,note in enumerate(entries)]
def compare():
    assert read(root/'api/final-health.json')['health']['status']=='ok'
    cfg = read('domains/spark/engine-config.json')
    hashes = {k:read(f'runs/spark-code-{n}/build/builds.json')['candidate']
              for k,n in [('parent','008'),('candidate','012')]}
    profile = read(root/'profile.json')
    with pair_lock():
        out.mkdir()
        write_json(out/'protocol.json',dict(tasks=tasks,profile=profile,repeats=5,scope='secondary only'))
        with CodeController(cfg,out) as ctrl:
            class Arm:
                def apply(self,p):
                    manifest=hashes[p['build']]
                    ctrl.switch(profile,manifest)
                    for host,role in ctrl.nodes:
                        assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[role]
            head=cfg['hosts'][0]
            def markers():
                lines=ssh(head, "docker logs dsv41-1017-exl3-tf 2>&1 | grep -F span_verify_rows || true")
                return [int(x) for x in re.findall(r'"span_verify_rows":(\d+)',lines)]
            def measure(cfg,tasks,policy):
                before=markers()
                sample=measure_grouped(cfg,tasks,policy,ctrl,out)
                after=markers()
                assert after[:len(before)]==before
                with (out/'verify-widths.jsonl').open('a') as f:
                    f.write(json.dumps({'rows':after[len(before):]})+'\n')
                return sample
            compare_engines(Arm(),cfg,tasks,{'build':'parent'},{'build':'candidate'},out,5,
                            measure=measure)
if __name__=='__main__':
    try: compare()
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-012/transcription'],check=True)
