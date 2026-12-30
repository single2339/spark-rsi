from pathlib import Path
r=Path(__file__).parent;prev=r.with_name('spark-code-027')
s=(prev/'package.py').read_text()
arm=int(__import__('json').loads((r/'train/result.json').read_text())['chosen'])
assert arm in (16,32)
s=s.replace("ev['chosen']=='16'",f"ev['chosen']=='{arm}'").replace("r/'gate.cu'","r/'down.cu'").replace("r/'cuda-exl3", "Path('runs/spark-code-027/cuda-exl3')/ 'PLACEHOLDER").replace("/ 'PLACEHOLDER/","/ '")
s=s.replace('routed_gu_2_or_3_bits','routed_down_2_or_3_bits')
a=s.index('        for (0..2) |proj|');b=s.index('        x.k2_gu =',a)
s=s[:a]+'''        for (k2s[2 * e_count .. 3 * e_count - 1]) |width_k2| {
            if (width_k2 != 4 and width_k2 != 6) x.routed_down_2_or_3_bits = false;
        }
'''+s[b:]
a=s.index("start=kernel.index('extern");b=s.index("inc=[",a)
s=s[:a]+f"""start=kernel.index('extern "C" __global__ __launch_bounds__(128) void routed{16 if arm==32 else 32}')
stop=kernel.index('extern "C"',start+8)
kernel=kernel[:start]+kernel[stop:]
"""+s[b:]
s=s.replace("kernel.replace('void routed16(', 'void tf_exl3_routed16(')", f"kernel.replace('void routed{arm}(', 'void tf_exl3_down{arm}(')")
s=s.replace('routed16: cuda.Function','down_tile: cuda.Function').replace('k.routed16 = module.function("tf_exl3_routed16")',f'k.down_tile = module.function("tf_exl3_down{arm}")')
a=s.index("a=src[e].index('    a = .{};'");b=s.index("once(e,old,body)",a)
s=s[:a]+f"""a=src[e].index('    a = .{{}};',src[e].index('    // down: grid (1, D'))
b=src[e].index('\\n\\n',a)
old=src[e][a:b]
body='''    const use_routed = k.routed_module != null and ex.routed_down_2_or_3_bits and d == 5120 and i == 1152 and slots == 7 and e == 385 and r <= 512 and cd[1] == 4 and cd[2] == 1;
    const shared_n = (r + rows_rows_d - 1) / rows_rows_d;
    // The gate/up launch has finished reading xg on this stream.
    if (use_routed) {{
        if (!routed_kernel_seen.swap(true, .monotonic)) std.debug.print("dsv41 routed down tile={arm} rows={{d}}\\\\n", .{{r}});
        try s.d.check(s.d.api.cuMemsetD32Async(sc.xg, 0x7fffffff, 2 * shared_n, s.handle), "initialize shared down work");
        a = .{{}};
        for ([_]u64{{ sc.work_d, sc.xg, sc.ids, sc.count }}) |v| a.add(v);
        i32a(&a, n_d);
        i32a(&a, shared_n);
        try launch(k.shared_list, s, .{{ (n_d+255)/256, 1, 1 }}, 256, &a);
    }}
    const native_n = if (use_routed) shared_n else n_d;
'''+old.replace('slots, n_d','slots, native_n').replace('a.add(sc.work_d);','a.add(if (use_routed) sc.xg else sc.work_d);').replace('if (n_d > 0)','if (native_n > 0)').replace('128, n_d','128, native_n')+'''
    if (use_routed) {{
        a = .{{}};
        for ([_]u64{{ sc.xd, sc.xd, ex.down_ptr, ex.down_ptr, ex.down_k2, ex.down_k2, sc.ids, sc.count, sc.members, sc.z }}) |v| a.add(v);
        for ([_]usize{{ i, d, p, 1, 4, maxm, slots, n_d }}) |v| i32a(&a, v);
        a.add(sc.work_d);
        try cuda.launch.launch(k.down_tile, .{{ .grid=.{{.x={32//arm},.y=@intCast(d/128),.z=@intCast(n_d)}}, .block=.{{.x=128}}, .shared={2*(arm*8+4*8*6)*16} }}, s, &a);
    }}'''
assert 'try launch(down' in old
"""+s[b:]
s=s.replace("'routed-gate-up'","'routed-down'").replace('Apply the faster exact 16-row grouped GEMM to routed gate/up',f'Apply the faster exact {arm}-row grouped GEMM to routed down')
(r/'package.py').write_text(s)
serv=(prev/'service-test.py').read_text().replace("version='027'","version='028'").replace('spark-code-027','spark-code-028').replace('dsv41 routed gate tile=16',f'dsv41 routed down tile={arm}')
(r/'service-test.py').write_text(serv)
(r/'report.py').write_text((prev/'report.py').read_text().replace('027','028').replace('routed-gate-up','routed-down'))
