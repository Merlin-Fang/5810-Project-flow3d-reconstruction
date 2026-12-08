"""Documented CLI; pipeline is a dry run unless --execute is supplied.

Default purpose=pilot, guarded budgets. Full training is prepared for separate
user authorization and is never selected implicitly from a pilot checkpoint.
"""
import argparse,json,os,sys,time,traceback
from pathlib import Path


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='experiments/cis5180_16k/defaults.json')
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('prepare-data');s.add_argument('--out')
    s=sub.add_parser('train');s.add_argument('--model',choices=['cvae','fm','rfnet'],required=True);s.add_argument('--run',required=True)
    s.add_argument('--seed',type=int,default=0);s.add_argument('--stop-after',type=int,required=True);s.add_argument('--resume',action='store_true');s.add_argument('--record-next',action='store_true')
    s.add_argument('--coarse-cache');s.add_argument('--purpose',choices=['pilot','full'],default='pilot')
    s=sub.add_parser('cache');s.add_argument('--stage1-run',required=True);s.add_argument('--out',required=True)
    s.add_argument('--limit',type=int,default=128);s.add_argument('--trials',type=int,default=1);s.add_argument('--purpose',choices=['pilot','full'],default='pilot')
    s=sub.add_parser('evaluate');s.add_argument('--run',required=True);s.add_argument('--out',required=True);s.add_argument('--cars',type=int,default=100);s.add_argument('--seed',type=int,default=2026)
    s=sub.add_parser('audit');s.add_argument('--what',choices=['inventory','loss','model'],required=True);s.add_argument('--out',required=True);s.add_argument('--model',default='cvae');s.add_argument('--tiles',type=int,nargs=2);s.add_argument('--coarse-cache')
    s=sub.add_parser('pipeline');s.add_argument('--route',choices=['cvae','fm_rfnet','both'],required=True);s.add_argument('--root',required=True)
    s.add_argument('--seeds',nargs='+',type=int,default=[0]);s.add_argument('--purpose',choices=['pilot','full'],default='pilot');s.add_argument('--execute',action='store_true');s.add_argument('--resume',action='store_true');s.add_argument('--trials',type=int,default=1)
    return p


def pipeline_plan(args,base):
    plan=[]
    for seed in args.seeds:
        root=Path(args.root);cvae=root/f'CIS5180_cvae_seed{seed}';fm=root/f'CIS5180_fm_seed{seed}';rf=root/f'CIS5180_rfnet_seed{seed}';cache=root/f'coarse_seed{seed}'
        if args.route in ['cvae','both']:plan.append(dict(action='train',model='cvae',seed=seed,run=str(cvae),stop=150 if args.purpose=='pilot' else base['cvae']['horizon']))
        if args.route in ['fm_rfnet','both']:
            plan.extend([dict(action='train',model='fm',seed=seed,run=str(fm),stop=150 if args.purpose=='pilot' else base['fm']['horizon']),
                dict(action='cache',run=str(fm),out=str(cache)),dict(action='train',model='rfnet',seed=seed,run=str(rf),coarse_cache=str(cache),stop=100 if args.purpose=='pilot' else base['rfnet']['horizon'])])
        for run in ([cvae] if args.route=='cvae' else [fm,rf] if args.route=='fm_rfnet' else [cvae,fm,rf]):
            for eval_seed in [2026,2027,2028]:plan.append(dict(action='evaluate',run=str(run),out=str(run/'evaluation'/f'seed_{eval_seed}'),seed=eval_seed,cars=8 if args.purpose=='pilot' else 100))
    return plan


def main():
    args=parser().parse_args();root=Path(__file__).resolve().parents[2]
    base=json.loads((root/args.config).read_text())
    if args.command=='pipeline':
        plan=pipeline_plan(args,base);print(json.dumps(dict(purpose=args.purpose,execute=args.execute,plan=plan),indent=2),flush=True)
        if not args.execute:return
    from .runtime import gpu_entry,verify_gpu,PeakMemory
    entry=gpu_entry()
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR','/tmp/cis5180_16k_compilation_cache')
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS','1')
    from .data import read,write,prepare_targets
    from .engine import train
    from .inference import generated_cache,evaluate
    from .audit import model_benchmark,loss_benchmark,inventory_and_paths
    target=Path(getattr(args,'run',None) or getattr(args,'out',None) or getattr(args,'root',None) or base['target_cache']).resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    write(target.parent/f'{target.name}_launch_{entry["PID"]}.json',dict(entry=entry,args=vars(args)))
    try:
        placement=verify_gpu(entry['GPU'])
        with PeakMemory(entry['GPU']) as memory:
            if args.command=='prepare-data':prepare_targets(base,Path(args.out or base['target_cache']).resolve())
            elif args.command=='train':train(args.run,base,args.model,args.seed,args.stop_after,args.resume,args.record_next,args.coarse_cache,args.purpose)
            elif args.command=='cache':generated_cache(args.stage1_run,args.out,args.limit,args.trials,args.purpose)
            elif args.command=='evaluate':evaluate(args.run,args.out,args.cars,args.seed)
            elif args.command=='audit':
                if args.what=='inventory':inventory_and_paths(base,args.out)
                elif args.what=='loss':loss_benchmark(base,args.out)
                else:model_benchmark(args.model,base,args.out,args.tiles,args.coarse_cache)
            elif args.command=='pipeline':
                for item in plan:
                    if item['action']=='train':
                        run=Path(item['run']);exists=run.exists()
                        if exists:
                            assert args.resume,'Existing run requires explicit resume'
                            if read(run/'latest.json')['updates']>=item['stop']:continue
                        train(run,base,item['model'],item['seed'],item['stop'],exists,False,item.get('coarse_cache'),args.purpose)
                    elif item['action']=='cache':
                        if Path(item['out']).exists():assert args.resume
                        else:generated_cache(item['run'],item['out'],128,args.trials,args.purpose)
                    else:
                        if Path(item['out']).exists():assert args.resume
                        else:evaluate(item['run'],item['out'],item['cars'],item['seed'])
        write(target.parent/f'{target.name}_resource_receipt_{entry["PID"]}.json',dict(status='PASS',entry=entry,placement=placement,peak_process_GPU_bytes=memory.peak))
    except Exception as error:
        traceback.print_exc();write(target.parent/f'{target.name}_failure_{entry["PID"]}.json',dict(error=repr(error),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
