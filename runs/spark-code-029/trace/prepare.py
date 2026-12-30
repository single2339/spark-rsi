from pathlib import Path
import difflib,json
r=Path(__file__).parent;parent=Path('runs/spark-code-024/parent-src');up=Path('runs/spark-code-001/upstream')
read=lambda p:json.loads(Path(p).read_text())
src={f:(parent/f).read_text() for f in read('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json')['source_files']}
f='zig/src/families/dsv41/lanes.zig'
a='            @memcpy(seq.items[w.start..], w.ids);'
b='            @memcpy(o.drafts[0..w.held], l.held[0..w.held]);'
c='            l.nheld = k;'
for mark,addon in [(a,r'''
            for (w.ids,0..) |token,j| std.debug.print("{{\"input_slot\":{d},\"begin\":{d},\"pos\":{d},\"token\":{d}}}\n",.{w.slot,w.start,w.start+j,token});'''),(b,r'''
            for (o.sampled,0..) |token,j| std.debug.print("{{\"pick_slot\":{d},\"begin\":{d},\"pos\":{d},\"token\":{d}}}\n",.{l.slot,w.stream.cache_len,w.stream.cache_len+j,token});'''),(c,r'''
            for (l.held[0..k],0..) |token,j| std.debug.print("{{\"draft_slot\":{d},\"begin\":{d},\"j\":{d},\"token\":{d}}}\n",.{l.slot,q0[i],j,token});''')]:
 assert src[f].count(mark)==1
 src[f]=src[f].replace(mark,mark+addon)
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/f).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f,s in src.items()))
