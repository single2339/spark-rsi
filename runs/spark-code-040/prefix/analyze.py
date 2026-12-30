"""Enumerate how much of each continuation must be available at prefill for a two-pass oracle."""
import base64
import itertools
import json
import runpy
import struct
from run import cases, root, read
from spark_rsi.evolve import write_json

def analyze():
    assert read(root/'quality.json')['rank_agreement']
    records=[json.loads(l) for l in (root/'capture/head.log').read_text().splitlines() if l.startswith('{')]
    picks={(x['prefix_group'],x['layer'],x['request']):list(struct.iter_unpack('<7i',base64.b64decode(x['picks'])))
           for x in records if 'prefix_group' in x}
    sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes']
    price={}
    for li,row in sizes.items():
        for e,n in enumerate(row):
            price[n]=price.get(n,0)|(1<<(385*li+e))
    def weight(bits):
        return sum(n*(bits&mask).bit_count() for n,mask in price.items())
    scan=read(root.parent/'scan/result.json')['ranks']['head']
    b34=read('runs/spark-code-034/final.json')['service']
    b39=read('runs/spark-code-039/final.json')['independent']['test']['original-vs-035']['rps']['original']
    budgets=[b34['train']['original_5x_budget_ms'],b34['independent']['original_5x_budget_ms'],4000/(5*b39)]
    result={}
    for i,(name,(qs,archive)) in enumerate(cases.items()):
        masks=read(archive)['ranks']['head']['masks']
        prompt=sum(masks[str(li)][0]<<(385*li) for li in range(40))
        pref=[];suff=[];caps=[];free_first_caps=[]
        for j,q in enumerate(qs):
            seq=q['oracle'][:-1]
            caps.append(next((k for k,t in enumerate(seq) if t not in q['prompt']),len(seq)))
            free_first_caps.append(next((k for k,t in enumerate(seq) if k and t not in q['prompt']),len(seq)))
            per_row=[0]*len(seq)
            for li in range(40):
                for k,ids in enumerate(picks[2*i,li,j]):
                    per_row[k]|=sum(1<<(li*385+e) for e in ids)
            a=[0];b=[0]
            for f in per_row:a.append(a[-1]|f)
            for f in reversed(per_row):b.append(b[-1]|f)
            pref.append(a);suff.append(b[::-1])
        lengths=[len(a)-1 for a in pref]
        dense=scan[name]['joint']['partial_dense_and_vocab_bytes']
        def plan(ks):
            front=prompt;tail=0
            for j,k in enumerate(ks):
                front|=pref[j][k];tail|=suff[j][k]
            waves=1+bool(tail)
            total=weight(front)+weight(tail)+waves*dense
            return dict(depths=list(ks),total_bytes=total,waves=waves,
                        ideal_ms_with_cache=(total-waves*(128<<20))/273e6)
        uniform={str(h):plan([min(h,n) for n in lengths]) for h in sorted({0,1,2,4,8,16,32,64,max(lengths)})}
        assert uniform['0']['total_bytes']==scan[name]['separate']['total_bytes']
        assert uniform[str(max(lengths))]['total_bytes']==scan[name]['joint']['total_bytes']
        row=dict(lengths=lengths,own_prompt_token_prefix_cap=caps,own_prompt_cap_with_free_first=free_first_caps,budget_ms=budgets[i],uniform=uniform)
        if name!='train':
            count=feasible=tail_ok=prompt_ok=free_first_ok=0;best_sum=best_max=best_prompt=None
            for ks in itertools.product(*(range(n+1) for n in lengths)):
                p=plan(ks);count+=1
                local=all(k<=c for k,c in zip(ks,caps))
                if local and (best_prompt is None or p['ideal_ms_with_cache']<best_prompt['ideal_ms_with_cache']):best_prompt=p
                if p['ideal_ms_with_cache']>budgets[i]:continue
                feasible+=1;tail_ok+=p['waves']==2;prompt_ok+=local
                free_first_ok+=all(k<=c for k,c in zip(ks,free_first_caps))
                if best_sum is None or (sum(ks),max(ks))<(sum(best_sum['depths']),max(best_sum['depths'])):best_sum=p
                if best_max is None or (max(ks),sum(ks))<(max(best_max['depths']),sum(best_max['depths'])):best_max=p
            row.update(vectors=count,feasible=feasible,feasible_with_tail=tail_ok,
                       feasible_with_own_prompt_tokens=prompt_ok,feasible_with_own_prompt_and_free_first=free_first_ok,best_own_prompt_token_plan=best_prompt,
                       minimum_total_depth_plan=best_sum,minimum_max_depth_plan=best_max)
        result[name]=row
    write_json(root/'frontier.json',dict(assumptions='Frozen teacher-forced true routes. Exact original weights. One prompt wave with a free correct prefix per request and at most one remaining perfect verification wave. Five dense projection families plus vocabulary projection per wave. Peak 273 decimal GB/s, free 128 MiB per pass, no other costs. A feasibility estimate, not HTTP or a general hardware limit.',cases=result))
if __name__=='__main__':
    analyze()
