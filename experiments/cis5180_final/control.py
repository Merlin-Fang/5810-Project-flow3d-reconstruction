"""Detached bounded-retry supervisors and standard-library status/resume/stop CLI."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil,traceback
from pathlib import Path
from .common import ROOT,ACTIVE,FLAGS,PYTHON,read,atomic,utc,identity,alive,root_path,launch_hashes,verify_launch_sources
CHILD=None;STOP=False
class DuplicateRunError(RuntimeError):pass

def env_for(gpu):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS=FLAGS,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',JAX_COMPILATION_CACHE_DIR='/tmp/cis5180_16k_compilation_cache',JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='1')
    return env

def lock_gpu(gpu):
    f=open(f'/tmp/cis5180_final_{os.getuid()}_gpu{gpu}.lock','a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        f.close();raise DuplicateRunError(f'GPU{gpu} final supervisor/worker lock already held; refusing duplicate')
    return f

def stop_signal(*_):
    global STOP
    STOP=True
    if CHILD and CHILD.poll() is None:
        current=identity(CHILD.pid)
        if current and 'experiments.cis5180_final.worker' in current['command'] and os.getpgid(CHILD.pid)==CHILD.pid:
            os.killpg(CHILD.pid,signal.SIGTERM)

def supervise(root,route):
    global CHILD
    gpu=2 if route=='cvae' else 3;lock=lock_gpu(gpu);directory=root/route;directory.mkdir(exist_ok=True)
    verify_launch_sources(root)
    if (directory/'SUCCESS.json').exists():print('Route already successful; no work',flush=True);return
    if (directory/'FATAL.json').exists():raise RuntimeError('Fatal failure requires diagnosis and explicit --acknowledge-failure to resume')
    signal.signal(signal.SIGHUP,signal.SIG_IGN);signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    supervisor=identity(os.getpid());assert supervisor
    atomic(directory/'process.json',dict(supervisor=supervisor,worker=None,GPU=gpu,UTC=utc()))
    tasks=[('train','cvae',s) for s in [0,1,2]] if route=='cvae' else [('train','fm',0),('cache',None,0),('train','rfnet',0)]
    for stage,model,seed in tasks:
        success=(root/f'CIS5180_{model}_seed{seed}'/'SUCCESS.json') if stage=='train' else root/'cache_SUCCESS.json'
        if success.exists():continue
        for retry in range(3):
            if STOP:break
            stamp=time.time_ns();logpath=directory/f'{stage}_{model or "coarse"}_seed{seed}_{stamp}.log'
            cmd=[PYTHON,'-m','experiments.cis5180_final.worker','--root',str(root),'--route',route,'--stage',stage,'--seed',str(seed)]
            if model:cmd+=['--model',model]
            state=dict(state='RUNNING',stage=stage,model=model,seed=seed,GPU=gpu,retry=retry,supervisor=supervisor,log=str(logpath),UTC=utc())
            with logpath.open('ab',buffering=0) as log:
                CHILD=subprocess.Popen(cmd,cwd=ROOT,env=env_for(gpu),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
                worker=identity(CHILD.pid);state['worker']=worker
                atomic(directory/'process.json',dict(supervisor=supervisor,worker=worker,GPU=gpu,command=cmd,UTC=utc()))
                atomic(directory/'status.json',state);print('START',stage,model,seed,'PID',CHILD.pid,'LOG',logpath,flush=True)
                code=CHILD.wait()
            state.update(exit_status=code,UTC=utc());atomic(directory/f'exit_{stamp}.json',state)
            if STOP:
                state['state']='STOPPED';atomic(directory/'status.json',state);return
            if code==0:
                assert success.is_file(),'Worker exited0 without stage success marker'
                break
            recoverable=code in [75,-signal.SIGTERM,-signal.SIGINT,-signal.SIGHUP,-signal.SIGKILL]
            if recoverable and retry<2:
                state['state']='RETRY_WAIT';atomic(directory/'status.json',state);print('BOUNDED RETRY',code,retry+1,flush=True)
                for _ in range(15):
                    if STOP:break
                    time.sleep(1)
                continue
            state.update(state='FAILED',recoverable=recoverable,message='Retry limit reached' if recoverable else 'Hard failure; no automatic retry')
            atomic(directory/'FATAL.json',state);atomic(directory/'status.json',state);return
        if STOP:
            atomic(directory/'status.json',dict(state='STOPPED',UTC=utc(),GPU=gpu));return
    atomic(directory/'SUCCESS.json',dict(UTC=utc(),GPU=gpu,tasks=tasks));atomic(directory/'status.json',dict(state='COMPLETE',UTC=utc(),GPU=gpu,supervisor=supervisor))

def launch(root,routes,ack=False):
    results=[]
    for route in routes:
        directory=root/route;directory.mkdir(exist_ok=True);p=directory/'process.json'
        launch_lock=open(directory/'launch.lock','a+')
        fcntl.flock(launch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if p.exists() and any(alive(x) for x in [read(p).get('supervisor'),read(p).get('worker')]):raise RuntimeError(f'{route} already alive')
        if (directory/'SUCCESS.json').exists():print(route,'already complete');continue
        if (directory/'FATAL.json').exists():
            if not ack:raise RuntimeError('Fatal marker present; diagnose before --acknowledge-failure')
            (directory/'FATAL.json').rename(directory/f'acknowledged_failure_{time.time_ns()}.json')
        # Check the physical device immediately before starting this independent route.
        subprocess.run([PYTHON,'-c','from experiments.cis5180_16k.runtime import gpu_entry; print(gpu_entry())'],cwd=ROOT,env=env_for(2 if route=='cvae' else 3),check=True)
        logfile=directory/'supervisor.log';cmd=[PYTHON,'-m','experiments.cis5180_final.control','supervise','--root',str(root),'--route',route]
        with logfile.open('ab',buffering=0) as out:
            p=subprocess.Popen(cmd,cwd=ROOT,env=env_for(2 if route=='cvae' else 3),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        atomic(directory/f'supervisor_launch_{p.pid}.json',dict(pid=p.pid,command=cmd,log=str(logfile),UTC=utc(),detached_session=True))
        results.append(dict(route=route,supervisor_pid=p.pid,log=str(logfile)))
        # Publish live identity before releasing the short launch mutex.
        for _ in range(40):
            recorded=read(directory/'process.json') if (directory/'process.json').exists() else {}
            if (recorded.get('supervisor') or {}).get('pid')==p.pid:break
            if p.poll() is not None:raise RuntimeError(f'Supervisor exited during startup; inspect {logfile}')
            time.sleep(.1)
        launch_lock.close()
    print(json.dumps(results,indent=2))

def report_status(root,as_json=False):
    result=dict(root=str(root),UTC=utc(),routes={})
    for route in ['cvae','fm_rfnet']:
        d=root/route;process=read(d/'process.json') if (d/'process.json').exists() else {};state=read(d/'status.json') if (d/'status.json').exists() else {}
        worker=read(d/'worker_status.json') if (d/'worker_status.json').exists() else {}
        state.update(supervisor_alive=alive(process.get('supervisor')),worker_alive=alive(process.get('worker')),process=process)
        if worker.get('pid')==(process.get('worker') or {}).get('pid'):state['progress']=worker
        names=[f'CIS5180_cvae_seed{s}' for s in [0,1,2]] if route=='cvae' else ['CIS5180_fm_seed0','CIS5180_rfnet_seed0']
        state['runs']={}
        for name in names:
            run=root/name;info={}
            for file in ['latest','best','last_validation','final','SUCCESS']:
                if (run/f'{file}.json').exists():info[file]=read(run/f'{file}.json')
            state['runs'][name]=info
        failure=sorted(d.glob('failure_*.json'))
        if failure:state['last_failure']=read(failure[-1])
        result['routes'][route]=state
    if as_json:print(json.dumps(result,indent=2));return
    print('Experiment:',root)
    for route,s in result['routes'].items():
        p=s.get('progress',{});proc=s['process'];print(f"\n{route}: {s.get('state','NOT_STARTED')}, supervisor={(proc.get('supervisor') or {}).get('pid')} alive={s['supervisor_alive']}, worker={(proc.get('worker') or {}).get('pid')} alive={s['worker_alive']}")
        print(' GPU',s.get('GPU'),'phase',p.get('phase'), 'model',p.get('model'),'seed',p.get('seed'),'update',p.get('update'),'/',p.get('horizon'))
        if 'completed_pairs' in p:print(' cache',p['completed_pairs'],'/',p['total_pairs'],p.get('split'))
        if 'estimated_current_stage_remaining_hours' in p:print(' estimated current training stage hours remaining:',round(p['estimated_current_stage_remaining_hours'],2))
        print(' worker log:',s.get('log'));print(' latest checkpoint:',p.get('latest_checkpoint'))
        for name,info in s['runs'].items():
            val=info.get('last_validation',{});best=info.get('best',{})
            print(' ',name,'checkpoint update',info.get('latest',{}).get('updates'),'complete',bool(info.get('SUCCESS')),'validation CD-L1',val.get('mean_CD_L1'),'trend',val.get('trend',{}).get('classification'))
            if best:print('   best:',best['checkpoint']['path'],'CD-L1',best['validation']['mean_CD_L1'])
        if s.get('last_failure'):print(' last failure:',s['last_failure']['error'])

def stop_routes(root,routes):
    for route in routes:
        d=root/route;p=d/'process.json'
        if not p.exists():continue
        record=read(p)
        if alive(record.get('supervisor')):
            current=identity(record['supervisor']['pid']);assert 'experiments.cis5180_final.control supervise' in current['command'] and str(root) in current['command']
            os.kill(current['pid'],signal.SIGTERM);print(route,'graceful stop requested; wait for saved checkpoint and exit')
        elif alive(record.get('worker')):
            current=identity(record['worker']['pid']);assert 'experiments.cis5180_final.worker' in current['command'] and str(root) in current['command'] and os.getpgid(current['pid'])==current['pid']
            os.killpg(current['pid'],signal.SIGTERM);print(route,'orphan worker graceful stop requested')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['launch','resume','status','stop','supervise']);parser.add_argument('--root');parser.add_argument('--route',choices=['both','cvae','fm_rfnet'],default='both');parser.add_argument('--acknowledge-failure',action='store_true');parser.add_argument('--json',action='store_true');args=parser.parse_args()
    root=root_path(args.root);routes=['cvae','fm_rfnet'] if args.route=='both' else [args.route]
    if args.action in ['launch','resume']:launch(root,routes,args.acknowledge_failure)
    elif args.action=='status':report_status(root,args.json)
    elif args.action=='stop':stop_routes(root,routes)
    else:
        assert args.route!='both'
        try:supervise(root,args.route)
        except BaseException as e:
            if isinstance(e,DuplicateRunError):print(str(e),file=sys.stderr);sys.exit(73)
            traceback.print_exc();d=root/args.route;d.mkdir(exist_ok=True);atomic(d/'FATAL.json',dict(UTC=utc(),error=repr(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
