from source import *
from spark_rsi.evolve import write_json
import sys
adaptive=sys.argv[1]=='ADAPT'
cap=5 if adaptive else int(sys.argv[1].removeprefix('CAP'))
label='ADAPT' if adaptive else f'CAP{cap}'
assert cap in (2,3,5)
r=Path(__file__).parent/label;r.mkdir(exist_ok=True)
orig,parent=sources()
config='zig/src/core/lanes/config.zig';eng='zig/src/core/lanes/engine.zig';ln='zig/src/families/dsv41/lanes.zig'
for n in [config,eng]:
    orig[n]=parent[n]=(up/n).read_text()
src=parent.copy()
for name in ['Config','Model']:
    key='pub const '+name+' = struct {'
    replace(src,config,key,key+'\n    solo_draft_cap: u32 = 0,')
key='            .node_probabilities = m.draft_probabilities,'
replace(src,config,key,'            .solo_draft_cap = m.solo_draft_cap,\n'+key)
key='            .draft_probabilities = drafting,'
replace(src,ln,key,'            .solo_draft_cap = if (drafting and self.m.world == 2 and self.m.eng.two == null and self.m.graphs == null and self.m.cfg.hidden == 5120) '+str(cap)+' else 0,\n'+key)
key='        } else if (requests.len == 1) requests[0].stream.held_levels = requests[0].depth;'
replace(src,eng,key,'''        } else if (requests.len == 1) {
            if (e.alone and !requests[0].early and requests[0].lanes == null and
                e.cfg.solo_draft_cap != 0 and requests[0].depth > e.cfg.solo_draft_cap) {
                one[0] = requests[0];
                one[0].depth = e.cfg.solo_draft_cap;
                asked = &one;
                const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
                if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))
                    std.debug.print("rsi solo CAP{d} requested={d}\\n", .{one[0].depth, requests[0].depth});
            }
            requests[0].stream.held_levels = asked[0].depth;
        }''')
if adaptive:
    old='            if (e.alone and !requests[0].early'
    new='''            const cap: u32 = if (requests[0].follow.len >= 3) e.cfg.solo_draft_cap else @min(3,e.cfg.solo_draft_cap);
            if (e.alone and !requests[0].early'''
    replace(src,eng,old,new)
    replace(src,eng,'requests[0].depth > e.cfg.solo_draft_cap','requests[0].depth > cap')
    replace(src,eng,'one[0].depth = e.cfg.solo_draft_cap;','one[0].depth = cap;')
    replace(src,eng,'rsi solo CAP{d} requested={d}', 'rsi solo ADAPT cap={d} requested={d}')
inc=patch(parent,src);full=patch(orig,src)
(r/'increment.patch').write_bytes(inc);(r/'candidate.patch').write_bytes(full)
write_json(r/'proposal.json',{**meta,'target':label,'hypothesis':('Use a five-position cap after two or more accepted drafts and three otherwise.' if adaptive else f'Limit the actual single-stream neural draft request to {cap} steps before distributed Markov passes and leave the downstream allocator adaptive.'),'source_files':{n:sha(s.encode()) for n,s in orig.items()},'parent_sha256':sha((base/'candidate.patch').read_bytes()),'child_sha256':sha(inc),'patch_sha256':sha(full)})
