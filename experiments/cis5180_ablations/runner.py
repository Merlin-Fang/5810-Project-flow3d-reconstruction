"""GPU-specific nohup supervisors. Admission checks never kill shared workloads."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .common import (DEFAULT, ROOT, PYTHON, read, atomic, utc, identity, alive,
                     environment, availability, verify_frozen, run_dir)


def lock_gpu(gpu):
    path=Path(f'/tmp/cis5180_cvae_ablation_{os.getuid()}_GPU{gpu}.lock')
    handle=path.open('a+')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle


def success_path(root,stage,seed):
    if stage=='train':return run_dir(root,seed)/'SUCCESS.json'
    return Path(root)/('E1_prior_sampling' if stage=='E1' else 'E3_conditioning')/'SUCCESS.json'


def call_worker(root,gpu,stage,seed,lock,attempt=0):
    route=Path(root)/f'GPU{gpu}';route.mkdir(parents=True,exist_ok=True)
    stamp=time.time_ns();logpath=route/f'{stage}_seed{seed}_attempt{attempt}_{stamp}.log'
    command=[PYTHON,'-m','experiments.cis5180_ablations.worker',stage,'--root',str(root),'--gpu',str(gpu),'--seed',str(seed)]
    start=time.monotonic()
    with logpath.open('xb',buffering=0) as output:
        process=subprocess.Popen(command,cwd=ROOT,env=environment(gpu),stdin=subprocess.DEVNULL,
             stdout=output,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
        record=dict(UTC=utc(),state='RUNNING',GPU=gpu,stage=stage,seed=seed,attempt=attempt,
                    supervisor=identity(os.getpid()),worker=identity(process.pid),command=command,log=str(logpath),started_ns=stamp)
        atomic(route/'process.json',record)
        print('START',stage,'seed',seed,'GPU',gpu,'worker',process.pid,'log',logpath,flush=True)
        code=process.wait()
    record.update(exit_status=code,ended_UTC=utc(),elapsed_seconds=time.monotonic()-start)
    atomic(route/f'exit_{stamp}.json',record)
    return code,record


def preflight_route(root,gpu):
    lock=lock_gpu(gpu);verify_frozen(root)
    for stage in ['preflight','preflight-resume']:
        availability(gpu)
        code,record=call_worker(root,gpu,stage,gpu,lock)
        if code:raise RuntimeError(f'Preflight failed, see {record["log"]}')
    print('GPU_PREFLIGHT_PASS',gpu,flush=True)


def supervise(root,gpu):
    lock=lock_gpu(gpu);verify_frozen(root);route=Path(root)/f'GPU{gpu}';route.mkdir(exist_ok=True)
    tasks=[('train',gpu)] if gpu<2 else [('E1',2),('E3',2),('train',2)]
    for stage,seed in tasks:
        if success_path(root,stage,seed).is_file():continue
        for attempt in range(3):
            try:gate=availability(gpu)
            except RuntimeError as error:
                atomic(route/'state.json',dict(state='PENDING_GPU',stage=stage,seed=seed,error=str(error),UTC=utc()))
                print('PENDING',error,flush=True);return
            atomic(route/'admission.json',gate)
            code,record=call_worker(root,gpu,stage,seed,lock,attempt)
            if code==0:
                assert success_path(root,stage,seed).is_file(),'Worker exited without complete-stage receipt'
                break
            recoverable=code in [75,-signal.SIGTERM,-signal.SIGINT,-signal.SIGHUP,-signal.SIGKILL]
            if recoverable and attempt<2:
                atomic(route/'state.json',dict(state='RETRY_WAIT',stage=stage,seed=seed,exit_status=code,next_attempt=attempt+1,UTC=utc()))
                time.sleep(15);continue
            atomic(route/'FATAL.json',dict(state='FAILED',stage=stage,seed=seed,exit_status=code,
                   recoverable=recoverable,log=record['log'],UTC=utc()))
            print('FAILED',stage,seed,code,flush=True);return
        atomic(route/'state.json',dict(state='STAGE_COMPLETE',stage=stage,seed=seed,UTC=utc()))
    atomic(route/'SUCCESS.json',dict(UTC=utc(),GPU=gpu,tasks=tasks))
    # Collection has its own lock and is idempotent. Training never depends on this conversation.
    from .collect import collect
    collect(root)


def launch(root,gpus):
    verify_frozen(root)
    for gpu in gpus:
        assert gpu in [0,1,2]
        route=Path(root)/f'GPU{gpu}';route.mkdir(parents=True,exist_ok=True)
        with (route/'launch.lock').open('a+') as mutex:
            fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (route/'process.json').exists():
                old=read(route/'process.json')
                if alive(old.get('supervisor')) or alive(old.get('worker')):
                    print('ALREADY_RUNNING',gpu,flush=True);continue
            if (route/'supervisor.json').exists() and alive(read(route/'supervisor.json').get('process')):
                print('ALREADY_RUNNING',gpu,flush=True);continue
            if (route/'SUCCESS.json').exists():print('COMPLETE',gpu,flush=True);continue
            if (route/'FATAL.json').exists():
                raise RuntimeError(f'GPU{gpu} has a hard-failure receipt; diagnose before any explicit recovery')
            assert read(Path(root)/'preflight'/f'CIS5180_det_preflight_seed{gpu}'/'PASS.json')['status']=='PASS'
            try:gate=availability(gpu)
            except RuntimeError as error:
                atomic(route/'state.json',dict(state='PENDING_GPU',error=str(error),UTC=utc()));print(error,flush=True);continue
            command=['nohup',PYTHON,'-m','experiments.cis5180_ablations.runner','supervise','--root',str(root),'--gpu',str(gpu)]
            with (route/'supervisor.log').open('ab',buffering=0) as output:
                process=subprocess.Popen(command,cwd=ROOT,env=environment(gpu),stdin=subprocess.DEVNULL,
                    stdout=output,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            receipt=dict(UTC=utc(),process=identity(process.pid),command=command,log=str(route/'supervisor.log'),
                         admission=gate,detached_session=True,stdin_DEVNULL=True)
            atomic(route/'supervisor.json',receipt)
            print(receipt,flush=True)


def status(root):
    print('ROOT',root)
    for gpu in range(3):
        route=Path(root)/f'GPU{gpu}';proc=read(route/'process.json') if (route/'process.json').exists() else {}
        state=read(route/'worker_status.json') if (route/'worker_status.json').exists() else {}
        sup=read(route/'supervisor.json') if (route/'supervisor.json').exists() else {}
        print('GPU',gpu,'supervisor',(sup.get('process') or {}).get('pid'),'alive',alive(sup.get('process')),
              'worker',(proc.get('worker') or {}).get('pid'),'alive',alive(proc.get('worker')))
        print(' phase',state.get('phase'),'update',state.get('update'),'seed',state.get('training_seed'),
              'cars',state.get('completed_cars'),'heartbeat',state.get('heartbeat_UTC'))
        print(' log',proc.get('log'))
        for name in ['FATAL.json','SUCCESS.json','state.json']:
            if (route/name).exists():print(' ',name,read(route/name))
    for stage in ['E1_prior_sampling','E3_conditioning']:
        print(stage,'COMPLETE' if (Path(root)/stage/'SUCCESS.json').is_file() else 'PENDING/RUNNING')


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','supervise','preflight','status'])
    p.add_argument('--root',default=str(DEFAULT));p.add_argument('--gpu',type=int);p.add_argument('--gpus',nargs='+',type=int,default=[0,1,2])
    a=p.parse_args();root=Path(a.root).resolve()
    if a.action=='launch':launch(root,a.gpus)
    elif a.action=='status':status(root)
    elif a.action=='preflight':preflight_route(root,a.gpu)
    else:
        try:supervise(root,a.gpu)
        except BaseException as error:
            import traceback
            traceback.print_exc();atomic(root/f'GPU{a.gpu}'/'FATAL.json',dict(UTC=utc(),error=repr(error),state='SUPERVISOR_FAILED'))
            raise


if __name__=='__main__':main()
