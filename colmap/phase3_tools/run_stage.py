"""Launch one sequential Phase 3 job through the preserved resource watchdog."""
import argparse,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'colmap/phase2/tools'))
from safety import run,GPU,PYTHON


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--model',choices=['kde','cvae','fm_rfnet','render','render_presentation','render_final','finalize'],required=True);a=p.parse_args()
    cfg=json.loads((a.run/'config.json').read_text());gpu=GPU if a.model in ('cvae','fm_rfnet') else None
    if a.model in ('render','render_presentation','render_final'):
        command=[PYTHON,Path(__file__).with_name('render_compare.py'),'--run',a.run.resolve()]
        if a.model=='render_presentation':command+=['--figures',a.run.resolve()/'presentation_v2']
        if a.model=='render_final':command+=['--figures',a.run.resolve()/'figures']
    elif a.model=='finalize':command=[PYTHON,Path(__file__).with_name('finalize.py'),'--run',a.run.resolve()]
    else:command=[PYTHON,Path(__file__).with_name('infer_one.py'),'--model',a.model,'--run',a.run.resolve()]
    cpu_only=a.model in ('render','render_presentation','render_final','finalize')
    run(command,a.run/'commands'/a.model,seconds=120 if cpu_only else 900,gpu=gpu,
        address_limit=cpu_only,env=cfg['environment'])
