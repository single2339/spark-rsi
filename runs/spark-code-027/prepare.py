from pathlib import Path
r=Path(__file__).parent
origin=Path('runs/spark-code-013/prepare.py')
s=origin.read_text().replace('runs/spark-code-009/parent-src','runs/spark-code-024/parent-src').replace('grouped-prefill-coalesce','grouped-gather-adaptive-draft').replace('n_gu, cgu);','n_gu, cgu, ex);')
exec(compile(s,str(origin),'exec'),{'__file__':__file__})
