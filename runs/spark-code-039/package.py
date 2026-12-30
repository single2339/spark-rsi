"""Compose the flat expert collective and the explicit-copy control on measured 035."""
import difflib
import hashlib
import json
from pathlib import Path

r=Path(__file__).parent
prior=r.with_name('spark-code-038')
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
assert json.loads((prior/'final.json').read_text())['recommended']=='035'
family='zig/src/families/dsv41/'
m,e,p,b,h=[family+t+'.zig' for t in ('model','exl3_experts','prompt','tri_basic','tri_hc')]
up=Path('runs/spark-code-001/upstream')
files=sorted(set(meta['source_files'])|{b,h})
raw={n:(up/n).read_text() for n in files}
base={n:(prior/'parent-source'/n).read_text() if n in meta['source_files'] else raw[n] for n in files}
sha=lambda s:hashlib.sha256(s).hexdigest()
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files).encode()
assert sha(diff(raw,base))==meta['patch_sha256']
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

for mode in ('copy','stride','verify'):
    s=base.copy()
    s[e]=rep(s[e],'        try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(g.out, src, g.rows * ob, s.handle), "pack rows");',
                   '        if (g.out != src) try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(g.out, src, g.rows * ob, s.handle), "pack rows");')
    a=s[m].index('    pub fn fillGroup('); z=s[m].index('\n    }',a)
    body=s[m][a:z]
    body=rep(body,'        var routed:', '''        const flat = grouped_head and e.world == 2 and total <= m.ch.cap;
        var routed:''')
    body=rep(body,'            ch.pm = try arena.take(n * c.hidden * 4);',
             '            if (!flat) ch.pm = try arena.take(n * c.hidden * 4);')
    if mode=='stride':
        body=rep(body,'            ch.gm = try arena.take(n * e.world * c.hidden * 4);','            if (!flat) ch.gm = try arena.take(n * e.world * c.hidden * 4);')
    body=rep(body,'                routed[j] =','                if (flat) ch.pm = m.ch.pm + rows * c.hidden * @sizeOf(f32);\n                routed[j] =')
    a0=body.index('            {\n                try e.comm.lib.check')
    z0=body.index('            for (states) |*state| prompt.endLayer',a0)
    old=body[a0:z0]
    collect='''            if (flat) {
                // The rank stride is the live layer row count, including any replay cut.
                try e.comm.allGather(m.ch.pm, m.ch.gm, rows * c.hidden, .f32, e.s);
                var offset: usize = 0;
                for (states) |*state| {
                    const ch = &state.ch;
                    const start = m.ch.gm + offset * c.hidden * @sizeOf(f32);
                    READ_VIEW
                    offset += ch.n;
                }
            } else {
'''+''.join('    '+line+'\n' for line in old.splitlines())+'            }\n'
    if mode=='copy':
        view='try e.ops.copyRows(e.s, start, rows * c.hidden * 4, ch.gm, ch.n * c.hidden * 4, ch.n * c.hidden * 4, e.world);'
    else:
        view='ch.gm = start;\n                    ch.gm_rank_rows = rows;'
    if mode=='verify':
        # The comparison uses the original per-request buffer, before repointing gm into the flat allocation.
        view='''try e.comm.allGather(ch.pm, state.reference, ch.n * c.hidden, .f32, e.s);
                    try e.s.synchronize();
                    const words = ch.n * c.hidden;
                    for (0..e.world) |rank| {
                        try e.d.check(e.d.api.cuMemcpyDtoH_v2(ref_host.ptr, state.reference + rank * words * 4, words * 4), "group reference");
                        try e.d.check(e.d.api.cuMemcpyDtoH_v2(flat_host.ptr, start + rank * rows * c.hidden * 4, words * 4), "rank-strided view");
                        if (!std.mem.eql(u32,ref_host[0..words],flat_host[0..words])) return error.WrongExpertGather;
                    }
                    '''+view
        body=rep(body,'shared: prompt.Shared = .{}','shared: prompt.Shared = .{}, reference: u64 = 0')
        body=rep(body,'            ch.gm = try arena.take(n * e.world * c.hidden * 4);','            ch.gm = try arena.take(n * e.world * c.hidden * 4);\n            state.reference = ch.gm;')
        body=rep(body,'        var routed:', '''        const ref_host = try m.gpa.alloc(u32,total*c.hidden);
        defer m.gpa.free(ref_host);
        const flat_host = try m.gpa.alloc(u32,total*c.hidden);
        defer m.gpa.free(flat_host);
        var routed:''')
        collect=collect.replace('            } else {\n',r'''                std.debug.print("{{\"verified_gather\":{d},\"words\":{d},\"rows\":{d}}}\n", .{li,rows*c.hidden*e.world,rows});
            } else {
''',1)
    body=rep(body,old,collect.replace('READ_VIEW',view))
    body=rep(body,'        const head_x =',r'''        if (flat) std.debug.print("{{\"rsi_flat\":\"MODE\",\"group\":{d},\"layers\":{d}}}\n",.{inputs.len,c.layers});
        const head_x ='''.replace('MODE',mode))
    s[m]=s[m][:a]+body+s[m][z:]
    if mode!='copy':
        s[p]=rep(s[p],'    gm: u64,','    gm_rank_rows: ?usize,\n    gm: u64,')
        s[p]=rep(s[p],'        ch.gm = try a.take','        ch.gm_rank_rows = null;\n        ch.gm = try a.take')
        s[p]=rep(s[p],'.gathered = ch.gm, .world = e.world,','.gathered = ch.gm, .rank_rows = ch.gm_rank_rows, .world = e.world,')
        for rows,count in [('n',2),('ch.n',1)]:
            old=f'tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, {rows}, c.hidden)'
            assert s[p].count(old)==count
            s[p]=s[p].replace(old,old.replace('hcPost(', 'hcPostStrided(')[:-1]+f', ch.gm_rank_rows orelse {rows})')
        signature=next(line for line in s[b].splitlines() if line.startswith('pub fn hcPost('))
        start=s[b].index(signature); end=s[b].index('\n}',start)+2
        old=s[b][start:end]
        s[b]=rep(s[b],old,signature+'\n    return hcPostStrided(t,gathered,h,post,comb,out,world,rows,d,rows);\n}\n\n'+old.replace('hcPost(','hcPostStrided(').replace('d: usize) !void','d: usize, rank_rows: usize) !void').replace('@intCast(rows * d)','@intCast(rank_rows * d)'))
        s[h]=rep(s[h],'pub const Posted = struct { gathered: u64, world: usize, h_out: u64 };','pub const Posted = struct { gathered: u64, world: usize, h_out: u64, rank_rows: ?usize = null };')
        off=s[h].index('pub fn hcMixPf(');end=s[h].index('\n}',off)
        fn=rep(s[h][off:end],'aot.int("RS", @intCast(rows * d))','aot.int("RS", @intCast((ps.rank_rows orelse rows) * d))')
        s[h]=s[h][:off]+fn+s[h][end:]
    out=r/mode;out.mkdir(exist_ok=True)
    full=diff(raw,s); child=diff(base,s)
    if mode=='verify':
        (out/'trace.patch').write_bytes(full)
    else:
        (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(child)
        manifest={**meta,'target':'flat-expert-allgather-'+mode,'hypothesis':'One contiguous expert AllGather with '+mode+' consumer', 'parent_sha256':meta['patch_sha256'],'child_sha256':sha(child),'patch_sha256':sha(full),'source_files':{n:sha(raw[n].encode()) for n in files if raw[n]!=s[n]}}
        (out/'proposal.json').write_text(json.dumps(manifest,indent=2)+'\n')
