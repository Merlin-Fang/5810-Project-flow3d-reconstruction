"""Continue at historical analysis after correcting its archived protocol filename."""
from pathlib import Path
source=Path(__file__).with_name('analyze_cpu.py').read_text()
# Load only pure helpers and released geometry, without rerunning completed audits.
exec(compile(source[:source.index("write(OUT/'protocol.json'")],__file__,'exec'))
start=source.index('def score_clouds(');end=source.index('metrics={};per={};latent_summaries=[]',start)
exec(compile(source[start:end],__file__,'exec'))
metrics={f'PCN_seed{s}':read(OUT/f'seed{s}/summary_metrics.json') for s in range(3)}
per={f'PCN_seed{s}':read(OUT/f'seed{s}/per_car_metrics.json') for s in range(3)}
latent_summaries=[read(OUT/f'seed{s}/latent_analysis.json') for s in range(3)]
exec(compile(source[source.index('oldroot='):],__file__,'exec'))
