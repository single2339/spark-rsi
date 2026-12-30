from source import *
from spark_rsi.evolve import write_json
r=Path(__file__).parent
prior=r.parent/'spark-solo-008/TRACE-WALL'
R='zig/src/families/dsv41/round.zig'
C='zig/kernels/cuda/experts_prefill.cu'
E='zig/src/families/dsv41/exl3_experts.zig'
def traced():
    orig,parent=sources()
    raw=(prior/'candidate.patch').read_bytes()
    info=json.loads((prior/'proposal.json').read_text())
    assert sha(raw)==info['patch_sha256']
    with tempfile.TemporaryDirectory() as tmp:
        for name,s in orig.items():
            path=Path(tmp)/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(s)
        subprocess.run(['git','apply','-'],input=raw,cwd=tmp,check=True)
        src={k:(Path(tmp)/k).read_text() for k in orig}
    return orig,parent,src
def save(arm,why,orig,parent,src):
    d=r/arm;d.mkdir()
    inc=patch(parent,src);full=patch(orig,src)
    (d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
    write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':why,'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
    return d
def add_split(src,production=False):
    replace(src,R,'pub const max_clocks = 512','pub const max_clocks = 1024')
    replace(src,R,'m_rt, m_gu, m_x };','m_rt, m_gu, m_x, expert_prep, expert_gate_up, expert_down };')
    key='    } else try exl3_experts.decodeTarget(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit, e.world == 2);'
    branch='''    } else {
        var launches = try exl3_experts.decodeLaunches(lay.experts,ch.xsd,rd.x,c.hidden,rd.pick,rd.mw,rd.pm,R,c.swiglu_limit);
        const fast = if (e.world == 2) exl3_experts.narrowGate(e.ex,lay.experts,ch.xsd.slots,R) else null;
        for (&launches) |*l| {
            const f = switch (l.kernel) {
                .prep => e.ex.decode_prep,
                .gate_up => fast orelse e.ex.cp[l.range][0] orelse return error.MissingKernel,
                .down => e.ex.cp[l.range][1] orelse return error.MissingKernel,
            };
            try cuda.launch.launch(f,l.cfg,e.s,&l.args);
            try rd.mark(e,switch(l.kernel){.prep=>.expert_prep,.gate_up=>.expert_gate_up,.down=>.expert_down});
        }
    }'''
    if production:
        branch=branch.replace('} else {','} else if (rd.timer != null or (rd.clk != 0 and rd.clk_marks)) {',1)[:-1]+key.strip()
    replace(src,R,key,branch)
def split_profile():
    orig,parent,src=traced();add_split(src)
    return save('SPLIT','Both-rank GPU timestamps at the original three expert kernel boundaries using the live narrow gate/up function.',orig,parent,src)
if __name__=='__main__':
    from build import compile_patch,cfg
    d=split_profile();compile_patch(cfg,d,d/'build')

options={
    'REGLOAD':'For the short EXL3 gate/up matrix, load each packed weight tile straight into warp registers; bypass the shared-memory ring, cp.async waits and per-step warp barriers. Preserve tensor-core accumulation order.',
    'VECTORZ':'In the fused gate/up activation epilogue, read four aligned FP32 partials per split with one vector load; preserve the original split order and arithmetic.',
    'TILEPAIR':'Schedule both projections and their K splits adjacent for each (expert, output-column tile), so the completing block can consume the partials earlier. Keep the same block count and split order.',
    'L2LINE':'Keep the two-stage weight ring and request a 128-byte L2 prefetch with asynchronous packed weight copies.'
}
def mutate(src,arm):
    if arm=='REGLOAD':
        start=src[C].index('void warp_tiles_cp',src[C].index('namespace tf_solo_gate'))
        a=src[C].index('    auto issue =',start);b=src[C].index('    auto lp =',a)
        assert 'if constexpr (WAIT)' in src[C][a:b]
        src[C]=src[C][:a]+'    static_assert(!WAIT, "small gate only");\n'+src[C][b:]
        a=src[C].index('        if (it + S - 1 < nkt)',start)
        b=src[C].index('        const uint32_t a[4]',a)
        src[C]=src[C][:a]+'''        const uint32_t* step = tp + (size_t)it * kstride;
        uint32_t w[NT][LW];
#pragma unroll
        for (int i=0; i<NT; ++i) {
#pragma unroll
            for (int l=0; l<LW; ++l) {
                const int word=l*32+lane;
                w[i][l]=word<TW ? __ldg(step+i*TW+word) : 0u;
            }
        }
'''+src[C][b:]
        replace(src,C,'uint32_t smem[RING > RED ? RING : RED];','uint32_t smem[RED];')
        # The register path never dereferences a ring pointer.
        key='uint32_t* ring = smem + warp * S * SW;'
        if key in src[C]: replace(src,C,key,'uint32_t* ring = smem;')
        replace(src,C,'    cp_async_wait<0>();\n    __syncthreads();','    __syncthreads();')
    elif arm=='VECTORZ':
        start=src[C].index('            float gv[4], uv[4];',src[C].index('namespace tf_solo_gate'))
        end=src[C].index('            epi_fwht128(gv',start)
        src[C]=src[C][:start]+'''            float gv[4] = {}, uv[4] = {};
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const size_t q = ((size_t)s * P + p) * N + n;
                const float4 g4 = __ldcg(reinterpret_cast<const float4*>(Z + q));
                const float4 u4 = __ldcg(reinterpret_cast<const float4*>(Z + q + (size_t)SK*P*N));
                gv[0] += g4.x; gv[1] += g4.y; gv[2] += g4.z; gv[3] += g4.w;
                uv[0] += u4.x; uv[1] += u4.y; uv[2] += u4.z; uv[3] += u4.w;
            }
'''+src[C][end:]
    elif arm=='TILEPAIR':
        replace(src,C,'const int u = nu - 1 - ur, by = rem % NY, bz = rem / NY;','const int u = nu - 1 - ur, by = rem / NZ, bz = rem % NZ;')
    elif arm=='L2LINE':
        replace(src,C,'cp.async.cg.shared.global [%0], [%1], 16, %2;', 'cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;')
    else:raise ValueError(arm)
def make(arm,why):
    orig,parent,src=traced()
    path='zig/src/families/dsv41/lanes_main.zig'
    replace(src,path,'ln.prof != null and admitted == finished + 1','ln.prof != null and par == 1 and admitted == finished + 1')
    add_split(src,production=True)
    mutate(src,arm)
    replace(src,E,'rsi solo THIN2 rows=',f'rsi solo {arm} rows=')
    return save(arm,why,orig,parent,src)
