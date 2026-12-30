"""Reuse the source-verified lane builder with this round's diagnostic patch."""
from pathlib import Path
builder = Path('runs/spark-code-009/build-trace.py')
exec(compile(builder.read_text(), str(builder), 'exec'), {'__file__': __file__})
