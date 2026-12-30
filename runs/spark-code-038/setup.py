import json
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
w=read(r.with_name('spark-code-037')/'workloads.json')
w['validation']=w['test']
w['test']=[dict(id='r38-'+k,prompt=p,expected=x,check='exact' if isinstance(x,str) else 'json',max_tokens=128) for k,p,x in [
    ('drawer','An inventory lists a red key in the lower drawer and a green key in the upper drawer. What color is the key in the upper drawer? Respond with one lowercase word.','green'),
    ('interval','Three ovens start at minute 10. Their timers ring at minutes 19, 33 and 46, respectively. Return only a JSON array containing their three elapsed times, in the same order.',[9,23,36]),
    ('log','Copy only the sentence that mentions a valve, including punctuation, from this shift log: Read the dial. Close the valve. Clean the glass.','Close the valve.'),
    ('chronology','Box P was sealed on March 18, box Q on March 11 and box R on March 24. Give only a JSON array of their box letters ordered from earliest to latest.',['Q','P','R'])]]
assert len({t['prompt'] for s in w.values() for t in s})==sum(map(len,w.values()))
write_json(r/'workloads.json',w)
primer=[dict(id='prime-'+key,prompt='A lab check requires a one-word response. The recorded label for this instrument is '+key+'. Read that label as written, preserve lowercase, and return only the label on its own, without punctuation or any other words.',expected=key,check='exact',max_tokens=24) for key in ('silver','orange','purple','yellow')]
write_json(r/'primer.json',primer)
write_json(r/'protocol.json',dict(parent='035',proposal='../spark-code-037/revised-proposal.json',mode='four FIFO requests, TP=2, unchanged model and independent contexts; real complete HTTP replies; overlap applies only to greedy short groups of four when each half contains at least 64 rows',primary='parallel versus 035, strictly positive paired mean on train/validation/fresh test with exact tokens, quality, SLO, original independent and fallback checks',mechanism='parallel versus serial and serial versus unsplit; per-rank CUDA event INTERVAL overlap in separate untimed primer, including waits; do not infer simultaneous SM occupancy',repeats=4,
    train_order=[['035','serial','parallel'],['parallel','serial','035'],['serial','035','parallel'],['parallel','035','serial']],
    test_order=[['original','035','parallel','serial'],['035','serial','original','parallel'],['serial','parallel','035','original'],['parallel','original','serial','035']]))
