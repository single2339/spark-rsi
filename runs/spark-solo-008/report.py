from pathlib import Path
import json,shutil
r=Path(__file__).parent
read=lambda f:json.loads(Path(f).read_text())
sel=read(r/'selection.json');d=read(r/'decision.json');release=read(r/'release-decision.json');health=read(r/'final-health.json')
best=d['selected'];refs=d['verification'];a,b=refs['A'],refs['B'];sa,sb=d['scores']['A'],d['scores']['B']
pct=lambda x,y:(x/y-1)*100
active=release['active']; assert all(x['tag'].endswith(':'+active) for x in health['ranks'].values())
if release['deployed']:
    dest=Path('domains/spark/patches/solo-small-moe-group');dest.mkdir(exist_ok=True)
    for name in ['candidate.patch','increment.patch','proposal.json']:shutil.copyfile(r/best/name,dest/name)
    shutil.copyfile('domains/spark/patches/solo-draft-acceptance/profile.json',dest/'profile.json')
train=read(r/'TRACE/phases-train/metrics.json')
summary=f"独立中文问答中，{best} 的单请求解码为 {sb['tps']:.2f} token/s，solo-006 为 {sa['tps']:.2f} token/s（{pct(sb['tps'],sa['tps']):+.2f}%）。当前服务版本为 {active}。"
table=[]
for key in ['solo-006']+[read(r/f'round-{j}.json')['candidate'] for j in [1,2,3]]:
    h=sel['history'][key];m=train if key=='solo-006' else h['profile']
    table.append(f"| {key} | {m['forward_mean_ms']:.3f} | {m['per_round']:.3f} | {h['tps']:.3f} | {h['e2e']:.3f} |")
wall=a['verify_wall'],b['verify_wall']
p=Path('docs/spark-single-stream-rsi-008.md')
p.write_text(f"""# TensorFold 小窗口 MoE 分组实验

{summary}

## 双机与负载

两台 DGX Spark 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。每次发送一个中文开放问题，关闭思考模式，使用贪心解码，生成到自然 EOS。开发集 9 题，每题两次 HTTP 请求。选择候选前封存 6 道独立题。独立集按 ABBA 排序，每组先预热。两对增益异号时额外运行一次 ABBA。

## 内核

参考 [spark-engine v0.3.22 小窗口 MoE 分组源码](https://github.com/fly9i/spark-engine/blob/v0.3.22/engine-rs/shim/ds41_mx.cu#L145-L205)。该实现对 P≤128 使用小窗口分组。TensorFold 在目标验证路径使用融合的分组及旋转内核，每行 7 个 slot，最多 4 行。新实现用单个 warp 对最多 28 个位置做匹配，保留专家 ID 升序、成员次序、无有效路由时的输出与发布 epoch。BITRANK 对专家 ID 的 9 个有效位投票，SHUFFLE 遍历有效专家的代表 lane。最后一轮固定 K=5120、slots=7 和 E=385，让编译器简化旋转路径的索引。其他形状保留原有分派。

开发阶段每个候选均在两台机器编译。每台分别用 48 组输入比较原核与新核的专家 ID、计数、成员、epoch、两组旋转结果和空路由输出。随后核对两个服务进程的实际执行标记。RSI 提案和实测反馈保存在运行目录。

| 版本 | 目标前向 ms/轮 | 实际提交 token/轮 | HTTP 解码 token/s | 含首 token 的端到端 token/s |
| --- | ---: | ---: | ---: | ---: |
"""+'\n'.join(table)+f"""

## 独立测试

| 指标 | solo-006 | {best} |
| --- | ---: | ---: |
| 验证调用平均耗时（ms/轮） | {wall[0]['mean_ms']:.3f} | {wall[1]['mean_ms']:.3f} |
| 验证调用 P50 / P95（ms/轮） | {wall[0]['p50_ms']:.2f} / {wall[0]['p95_ms']:.2f} | {wall[1]['p50_ms']:.2f} / {wall[1]['p95_ms']:.2f} |
| 目标前向（ms/轮） | {a['forward_mean_ms']:.3f} | {b['forward_mean_ms']:.3f} |
| 每轮实际提交 token | {a['per_round']:.4f} | {b['per_round']:.4f} |
| 每轮接受的草稿 token | {a['accepted']/a['rounds']:.4f} | {b['accepted']/b['rounds']:.4f} |
| HTTP 单请求解码（token/s） | {sa['tps']:.3f} | {sb['tps']:.3f} |
| HTTP 端到端（token/s） | {sa['e2e']:.3f} | {sb['e2e']:.3f} |

原生独立回放核对了 {a['tokens']} 个输出 token ID，含 EOS。每轮提交数取输出序列在该轮前后的长度差，排除预填充给出的首 token。两个版本各重放 {a['rounds']} 轮，提交分布为 {dict(sorted(a['commit_hist'].items()))}（token 数对应轮数）。HTTP 同时核对文本、token 指纹、用量及停止原因。配对速度变化分别为 {', '.join(f'{(x-1)*100:+.2f}%' for x in d['pairs'])}。

每轮验证调用计时覆盖双机发送、目标前向、状态吸收及取回验证结果，使用独立计时构建。原始每轮耗时和提交量位于 `TRACE-WALL/phases-independent/profile.json` 与 `{best}-WALL/phases-independent/profile.json`。HTTP 测速使用服务构建，按首末流式内容块的时间差加权汇总。原生计时与 HTTP 来自不同请求。

## 晋级与恢复

按冻结规则，以逐 token 一致和独立集汇总解码速度正收益决定晋级。两台设备的运行镜像、PID 1 二进制及回滚脚本均已核验。120 token/s 需要在当前每轮提交量下把完整轮次压到约 {b['per_round']*1000/120:.2f} ms。

[本轮制品和逐请求记录](../runs/spark-solo-008/) · [冻结的独立测试决策](../runs/spark-solo-008/decision.json) · [线上核验](../runs/spark-solo-008/final-health.json)
""")
index=Path('README.spark.md');s=index.read_text()
if p.name not in s:
    prev='本轮用相同前缀诊断 solo-006 的首位草稿错误。'
    s=s.replace(prev,summary+'[小窗口 MoE 分组与独立实测](docs/'+p.name+')\n\n'+'上一轮用相同前缀诊断 solo-006 的首位草稿错误。',1).replace('当前线上为 solo-006。[原因诊断','该轮保留 solo-006。[原因诊断',1)
    index.write_text(s)
