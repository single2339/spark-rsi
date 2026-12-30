from pathlib import Path
source=Path('runs/spark-code-009/build-trace.py')
exec(compile(source.read_text(),str(source),'exec'),{'__file__':__file__})
