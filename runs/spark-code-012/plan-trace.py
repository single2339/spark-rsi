"""Identify which planned rows reach the verifier on the fixed training workload."""
import difflib, hashlib, json, subprocess, sys, threading
from unittest.mock import patch
from spark_rsi import bench
from pathlib import Path
from spark_rsi import engine_code as code
from spark_rsi.bench import benchmark
from spark_rsi.evolve import write_json
root=Path(__file__).parent
def load(p):
    return json.loads(p.read_text())
name='zig/src/core/lanes/windows.zig'
before=(root/'source'/name).read_text()
def replace(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
after=replace(before,'    if (p.kind == .head and p.held > 0 and p.parents', '''
    std.debug.print("span_plan prompt={d} emitted={d} kind={s} held={d} copied={d} tree={d} lanes={d} gate={d}\\n", .{s.prompt_len, s.emitted().len, @tagName(p.kind), p.held, p.tokens.len, @intFromBool(p.parents != null), @intFromBool(p.lanes != null), @intFromBool(s.gate != null)});
    if (p.kind == .head and p.held > 0 and p.parents''')
after=replace(after,'                if (n > p.held', '''                std.debug.print("span_search prompt={d} emitted={d} native={d} result={d} cap={d}\\n", .{s.prompt_len,s.emitted().len,p.held,n,cap});
                if (n > p.held''')
after=replace(after,'        if (p.kind == .head) p.stream.granted = c;', '''        std.debug.print("span_allocation prompt={d} emitted={d} kind={s} proposed={d} granted={d}\\n", .{p.stream.prompt_len,p.stream.emitted().len,@tagName(p.kind),p.count(),c});
        if (p.kind == .head) p.stream.granted = c;''')
path=root/'trace-edit'
path.mkdir()
b=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+name,tofile='b/'+name)).encode()
(path/'candidate.patch').write_bytes(b)
write_json(path/'proposal.json',dict(file=name,phase='draft_span_trace',hypothesis='Measure per-stream planner eligibility, extension and row allocation.',source_sha256=hashlib.sha256(before.encode()).hexdigest(),patch_sha256=hashlib.sha256(b).hexdigest()))
code.compose_patch(root/'service',path,Path('runs/spark-code-001/upstream'),root/'trace-service')
cfg=load(Path('domains/spark/engine-config.json'))
with code.pair_lock():
    code.compile_patch(cfg,root/'trace-service',root/'trace-build')
out=root/'plan-trace'
try:
    with code.pair_lock():
        out.mkdir()
        with code.CodeController(cfg,out) as ctrl:
            manifest=load(root/'trace-build/builds.json')['candidate']
            ctrl.switch(load(root/'profile.json'),manifest)
            for host,role in ctrl.nodes:
                assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[role]
            tasks=load(root/'workloads.json')['train']
            head=cfg['hosts'][0]
            def trace():
                return code.ssh(head,"docker logs dsv41-1017-exl3-tf 2>&1 | grep -E 'span_(plan|search|allocation|verify_rows)' || true").splitlines()
            first=trace()
            request=bench.request_task
            def marked_request(cfg,task,at):
                result=request(cfg,task,at)
                if threading.current_thread() is threading.main_thread():
                    warm_end[:] = trace()
                return result
            warm_end=list(first)
            with patch.object(bench,'request_task',marked_request):
                sample=benchmark(cfg,tasks,cfg['engine_client_policy'])
            write_json(out/'sample.json',sample)
            lines=trace()
            assert lines[:len(warm_end)]==warm_end and warm_end[:len(first)]==first
            (out/'warmup.log').write_text('\n'.join(warm_end[len(first):])+'\n')
            (out/'trace.log').write_text('\n'.join(lines[len(warm_end):])+'\n')
            ref=load(root/'api/train/0-baseline.json')
            assert not sample['faults'] and sample['metrics']['quality_pass_rate']==1
            assert [(x['id'],x['engine']['token_sha']) for x in ref['rows']]==[(x['id'],x['engine']['token_sha']) for x in sample['rows']]
            assert any('span_search' in x for x in lines[len(first):])
finally:
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-012/plan-trace'],check=True)
