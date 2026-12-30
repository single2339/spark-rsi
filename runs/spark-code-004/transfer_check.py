from pathlib import Path
import json
from spark_rsi.bench import benchmark,http_json
from spark_rsi.engine_code import pair_lock
p=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
tasks=json.loads((p/'transfer-tasks.json').read_text())['train']
with pair_lock():
    lengths=[]
    for task in tasks:
        body={'model':cfg['model'],'messages':[{'role':'user','content':task['prompt']}],'add_generation_prompt':True,
              'chat_template_kwargs':{'thinking':False}}
        with http_json(cfg['endpoint']+'/tokenize',body) as response:
            lengths.append(len(json.load(response)['tokens']))
    assert 64 <= sum(min(n,128) for n in lengths) <= sum(lengths) <= 488
    sample=benchmark(cfg,tasks,cfg['engine_client_policy'])
    assert not sample['faults'] and sample['metrics']['quality_pass_rate']==1
    assert lengths==[x['usage']['prompt_tokens'] for x in sample['rows']]
    (p/'transfer/reference.json').write_text(json.dumps(sample,indent=2)+'\n')
    print(lengths)
