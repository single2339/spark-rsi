"""Collect private projection inputs or replay fitted features through the two original vocabulary shards."""
import base64,hashlib,io,json,os,subprocess,sys,tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import CodeController,pair_lock,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(path):return json.loads(Path(path).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('runs/spark-code-032/wide/train-protocol.json')['profile']
def workloads():
    if (r/'workloads.json').exists():return read(r/'workloads.json')
    calibration=[]
    questions=['How can an experiment isolate heat loss from an enclosure?','How does mass distribution affect a rotating wheel?',
               'Why compare examples when studying register in a language?','What can repeated surveys tell us about an arch bridge?',
               'Why monitor fermentation over several days?','Why do some planets appear to move backwards?',
               'What makes a field sample reproducible?','Why fix the reduction order in a parallel program?']
    for index,content in enumerate(read(r/'calibration.json')):
        user_text=content if index<8 else questions[index-8]
        with http_json(cfg['endpoint']+'/tokenize',dict(model=cfg['model'],messages=[dict(role='user',content=user_text)],chat_template_kwargs={'thinking':False},add_generation_prompt=True)) as resp:
            ids=json.load(resp)['tokens']
        assert len(ids)<=128 and ids.count(128822)==1 and ids[-1]==128822
        if index>=8:
            with http_json(cfg['endpoint']+'/tokenize',dict(model=cfg['model'],prompt=content,add_special_tokens=False)) as resp:tail=json.load(resp)['tokens']
            assert tail and 128822 not in tail and len(ids)+len(tail)<=128
            ids+=tail
        calibration.append(dict(prompt=ids))
    assert len(calibration)==16
    sets=[read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4],read('runs/spark-code-034/independent-input.json'),read('runs/spark-code-040/independent-input.json')]
    batches=[calibration[i:i+4] for i in range(0,16,4)]
    for full in (True,False):
        for qs in sets:
            batches.append([dict(prompt=q['prompt']+(q['oracle'][:-1] if full else []),gold=q['oracle'] if full else q['oracle'][:1]) for q in qs])
    for qs in batches:assert len(qs)==4 and sum(len(q['prompt']) for q in qs)<=640
    write_json(r/'workloads.json',batches);return batches
mode=sys.argv[1]
assert mode in ('capture','evaluate')
digest=read(r/'trace-build.json')['sha256']
out=r/('repeat' if '--repeat' in sys.argv else mode)
def sshcmd(h,cmd,**kw):return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',h,cmd],check=True,**kw)
if not (out/'final-health.json').exists():
    out.mkdir(exist_ok=True)
    try:
        with pair_lock(),CodeController(cfg,out) as ctrl:
            preflight(cfg)
            batches=workloads()
            if mode=='evaluate':batches=batches[4:]
            reqs=[dict(name=f'g{i}-q{j}',prompt=q['prompt'],max_tokens=1) for i,qs in enumerate(batches) for j,q in enumerate(qs)]
            ctrl.phase,ctrl.current='changing',None;ctrl.journal()
            for h,role in ctrl.nodes:ctrl.remote(h,role,'stop')
            for h,role in ctrl.nodes:
                ctrl.remote(h,role,'prepare',phase_profile=True,requests=reqs,profile=profile,inflight=4,binary=digest,native_timing=True)
                if mode=='evaluate':
                    data=(r/('projection-'+role+'.bin')).read_bytes()
                    buf=io.BytesIO()
                    with tarfile.open(fileobj=buf,mode='w') as tar:
                        member=tarfile.TarInfo('rsi-lens-input.bin');member.size=len(data);member.mode=0o444
                        tar.addfile(member,io.BytesIO(data))
                    sshcmd(h,'docker cp - dsv41-1017-exl3-tf:/tmp',input=buf.getvalue())
            for h,role in reversed(ctrl.nodes):ctrl.remote(h,role,'start')
            def collect(node):
                h,role=node
                rc=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=400).strip()
                log=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1');(out/(role+'.log')).write_text(log)
                assert rc=='0',(role,log[-1600:])
                if mode=='capture':
                    with (out/(role+'.bin')).open('wb') as fp:
                        sshcmd(h,"bash -o pipefail -c 'docker cp dsv41-1017-exl3-tf:/tmp/rsi-lens-capture.bin - | tar -xO'",stdout=fp)
            with ThreadPoolExecutor(2) as pool:list(pool.map(collect,ctrl.nodes))
    finally:
        if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
batches=workloads()
if mode=='evaluate':batches=batches[4:]
def events(role):
    return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
events_head=events('head')
seen=[x for x in events_head if 'joint_group'in x]
assert seen==[x for x in events('worker') if 'joint_group'in x]
assert len(seen)==4*len(batches)
import struct
for row in seen:
    q=batches[row['joint_group']][row['stream']]
    if 'gold' in q:
        pred=[t for t, in struct.iter_unpack('<I',base64.b64decode(row['tokens']))]
        assert pred==q['gold'],(row['joint_group'],row['stream'],pred,q['gold'])
replies=[v for v in events_head if 'reply'in v]
assert len(replies)==4*len(batches)
for i,qs in enumerate(batches):
    for j,q in enumerate(qs):
        reply=next(v for v in replies if v['name']==f'g{i}-q{j}')
        if 'gold'in q:assert reply['reply']==q['gold'][-1:],(reply,q['gold'])
write_json(out/'checked.json',dict(batches=len(batches),complete_gold_positions=sum(len(q.get('gold',[])) for qs in batches for q in qs),
           sha256={role:hashlib.sha256((out/(role+'.bin')).read_bytes()).hexdigest() for role in ('head','worker')} if mode=='capture' else None))
