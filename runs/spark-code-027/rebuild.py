"""Reuse the isolated compiler cache after correcting the buffer release API."""
from pathlib import Path
import subprocess,sys
r=Path(__file__).parent
s=(r/'build.py').read_text()
a=s.index('    ssh(builder, f\'umask 077;');b=s.index('    build = ',a)
work='.local/state/spark-rsi/expert-replay-53131a83a2894ff0a4f4095d3238b673'
head=s[:a].replace("work = '.local/state/spark-rsi/expert-replay-' + uuid.uuid4().hex","work = "+repr(work))
cmd=s[s.index('    def cmd('):s.index('    cmd(builder,',a)]
f='zig/src/families/dsv41/exl3_experts.zig'
p=(r/'trace.patch').read_text().split('--- a/')
diff='--- a/'+next(d for d in p if d.startswith(f+'\n'))
fix="    cmd(builder, f'cat > {work}/src/{target_file}', input=(Path('runs/spark-code-001/upstream')/target_file).read_bytes())\n    cmd(builder, f'cd {work}/src && git apply -', input=delta.encode())\n"
exec(compile(head+cmd+fix+s[b:],str(r/'build.py'),'exec'),{'__file__':str(r/'build.py'),'target_file':f,'delta':diff})
