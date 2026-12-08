"""Small vehicle-specific launcher reusing Phase 2/3 implementations and safety."""
import argparse,json,sys,fcntl
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'colmap/phase2/tools'))
from safety import run,GPU,PYTHON


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--vehicle',choices=['usps','pickup','hona'],required=True)
    p.add_argument('--stage',choices=['moge','inspect','prepare','configure','kde','cvae','fm_rfnet','render','finalize'],required=True)
    a=p.parse_args();out=a.root.resolve();spec=json.loads((out/(a.vehicle+'_preprocessing.json')).read_text())
    vehicle=out/(a.vehicle+'_'+Path(spec['image']).stem);vehicle.mkdir(exist_ok=True)
    stage=a.stage;gpu=None;seconds=120;env={};program=PYTHON;address_limit=True
    if stage=='moge':
        gpu=spec.get('gpu_uuid',GPU);seconds=300;address_limit=False;program=str(ROOT/'colmap/phase2/envs/moge2/bin/python')
        env=json.loads((ROOT/'colmap/phase2/setup/moge_inference_environment.json').read_text())
        for key,folder in [('HF_HOME','hf_cache'),('TORCH_HOME','torch_cache'),('CUDA_CACHE_PATH','cuda_cache')]:env[key]=str(vehicle/folder)
        command=[program,ROOT/'colmap/phase2/tools/moge_pilot.py','--output',vehicle/'moge','--image',Path(spec['image']).name,
                 '--source',spec['image'],'--mask-config',out/(a.vehicle+'_mask.json'),'--size','512','--tokens','1200']
    elif stage=='inspect':command=[program,ROOT/'colmap/phase2/tools/inspect_moge.py','--run',vehicle/'moge']
    elif stage=='prepare':command=[program,ROOT/'colmap/phase2/tools/prepare_partial.py','--run',vehicle/'moge','--output',vehicle/spec.get('partial_directory','partial'),'--spec',out/(a.vehicle+'_preprocessing.json')]
    elif stage=='configure':command=[program,Path(__file__).with_name('configure.py'),'--vehicle',vehicle,'--gpu-uuid',spec.get('gpu_uuid',GPU)]
    else:
        completion=vehicle/'completion';cfg=json.loads((completion/'config.json').read_text());env=cfg['environment']
        if stage in ['kde','cvae','fm_rfnet']:
            gpu=spec.get('gpu_uuid',GPU) if stage!='kde' else None;seconds=900;address_limit=False
            command=[program,ROOT/'colmap/phase3_tools/infer_one.py','--run',completion,'--model',stage]
        elif stage=='render':command=[program,ROOT/'colmap/phase3_tools/render_compare.py','--run',completion,'--figures',completion/'figures']
        else:command=[program,Path(__file__).with_name('verify_vehicle.py'),'--vehicle',vehicle]
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',MPLCONFIGDIR=str(vehicle/'matplotlib_cache'))
    command_name=stage+'_'+spec['partial_directory'] if stage=='prepare' and spec.get('partial_directory') else stage
    with (vehicle/'stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(command,vehicle/'commands'/command_name,seconds=seconds,gpu=gpu,address_limit=address_limit,env=env)
        usage=json.loads((vehicle/'commands'/command_name/'usage.json').read_text())
        if usage['returncode']!=0 or usage['stop_reason'] is not None:raise RuntimeError(usage)
