from pathlib import Path
import tempfile,subprocess,json,hashlib,difflib
r=Path(__file__).parent;parent=Path('domains/spark/patches/grouped-prefill-coalesce')
u=Path('runs/spark-code-001/upstream');base=json.loads((parent/'proposal.json').read_text())
q=r/'proposal-draft';reply=json.loads((q/'proposal.json').read_text())
family='zig/src/families/dsv41/'
files=sorted(set(base['source_files'])|{family+'draft.zig',family+'tri_hc.zig'})
sha=lambda b:hashlib.sha256(b).hexdigest()
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
with tempfile.TemporaryDirectory() as d:
    d=Path(d)
    for f in files:(d/f).parent.mkdir(parents=True,exist_ok=True);(d/f).write_bytes((u/f).read_bytes())
    subprocess.run(['/usr/bin/git','apply','-'],cwd=d,input=(parent/'candidate.patch').read_bytes(),check=True)
    assert sha((d/reply['file']).read_bytes())==reply['source_sha256']
    subprocess.run(['/usr/bin/git','apply','-'],cwd=d,input=(q/'candidate.patch').read_bytes(),check=True)
    f=d/(family+'model.zig');s=f.read_text();s=rep(s,'    /// The drafter\'s batched pass for N streams:', '    var reported_wide_pass = false;\n\n    /// The drafter\'s batched pass for N streams:')
    key='        try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, null);'
    s=rep(s,key,'''        if (dr.n == 8 and steps > 5 and !reported_wide_pass) {
            std.debug.print("{{\\"wide_draft_steps\\":{d}}}\\n", .{steps});
            reported_wide_pass = true;
        }
        if (dr.n != 8 or tokens.len <= 4) return dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, null);
        var all_drafts: @TypeOf(dr.drafts) = undefined;
        var all_confs: @TypeOf(dr.confs) = undefined;
        var start: usize = 0;
        while (start < tokens.len) {
            const end = @min(start + 4, tokens.len);
            try dr.pass(&m.eng, &m.ch, pool, tokens[start..end], q0[start..end], slots[start..end], steps, null);
            @memcpy(all_drafts[start..end], dr.drafts[0..end-start]);
            @memcpy(all_confs[start..end], dr.confs[0..end-start]);
            start = end;
        }
        @memcpy(dr.drafts[0..tokens.len], all_drafts[0..tokens.len]);
        @memcpy(dr.confs[0..tokens.len], all_confs[0..tokens.len]);
        dr.streams = tokens.len;''')
    f.write_text(s)
    f=d/(family+'draft.zig');s=f.read_text()
    key='            kc = try tri_norm.rowmmGate(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, R, c.hidden, ne);'
    s=rep(s,key,'''            if (dr.n == 8 and ne == 128 and R != 5 and R != 10 and R != 15 and R >= 5) {
                // The installed drafter has 5- and 10-row routing projections.
                var done: usize = 0;
                while (done < R) {
                    const tile: usize = if (R - done >= 10) 10 else 5;
                    const start = @min(done, R - tile);
                    kc = try tri_norm.rowmmGate(e.t, dr.x + start * c.hidden * 2, c.hidden,
                        lay.gate_w, dr.gl + start * (c.hidden / 256) * ne * 4, tile, c.hidden, ne);
                    done = start + tile;
                }
            } else {
    '''+key+'''
            }''')
    f.write_text(s)
    f=d/(family+'lanes.zig');s=f.read_text()
    s=rep(s,'pub const window_rows = 6;','pub const window_rows = 9;')
    s=rep(s,'        const drafting = self.m.drafting();','''        const drafting = self.m.drafting();
        const width: usize = if (self.m.dr) |dr| (if (dr.n == 8) window_rows else 6) else 6;''')
    s=rep(s,'            .exact_width = window_rows,','            .exact_width = @intCast(width),')
    s=rep(s,'            .window_costs = self.wc[0..],','            .window_costs = self.wc[0..width],')
    f.write_text(s)
    # Eight draft rows never request the unsupported 6-row posted mix. The target
    # may verify six rows; preserve its existing handler unless the kit needs a fallback.
    f=d/(family+'tri_hc.zig');s=f.read_text()
    # No 6-row shadow pass in the service version; leave tri_hc unchanged.
    out=r/'draft-service';out.mkdir(exist_ok=True)
    used={f:sha((u/f).read_bytes()) for f in files if (d/f).read_bytes()!=(u/f).read_bytes()}
    patch=''.join(line for f in used for line in difflib.unified_diff((u/f).read_text().splitlines(True),(d/f).read_text().splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode()
    (out/'candidate.patch').write_bytes(patch)
    (out/'proposal.json').write_text(json.dumps({**base,'target':'draft-horizon','hypothesis':reply['hypothesis'],'source_files':used,'patch_sha256':sha(patch),'parent_sha256':base['patch_sha256'],'child_sha256':sha((q/'candidate.patch').read_bytes())},indent=2)+'\n')
