"""GPU workers for bounded preflight, independent evaluations and PCN training."""
import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from .common import (DEFAULT, read, atomic, utc, digest, verify_frozen, verify_gpu,
                     stage_status, run_dir)


def config_for(root,seed):
    return read(Path(root)/'configs'/f'det_seed{seed}.json')


def latest_complete(run):
    completed=[]
    for p in (Path(run)/'checkpoints').glob('update_*'):
        if (p/'receipt.json').is_file() and (p/'state/_CHECKPOINT_METADATA').is_file():
            receipt=read(p/'receipt.json')
            metadata=read(p/'state/_CHECKPOINT_METADATA')
            if metadata.get('commit_timestamp_nsecs'):completed.append(receipt)
    return max(completed,key=lambda r:r['updates']) if completed else None


def save(model,opt,run,data,config):
    from experiments.cis5180_16k.engine import checkpoint,state_hash
    step=int(model.updates[...]);path=Path(run)/'checkpoints'/f'update_{step:08d}'
    if path.exists():
        if (path/'receipt.json').is_file() and (path/'state/_CHECKPOINT_METADATA').is_file():
            r=read(path/'receipt.json')
            assert r['model_sha256']==state_hash(model) and r['optimizer_sha256']==state_hash(opt)
            return r
        incomplete=Path(run)/'incomplete_checkpoints';incomplete.mkdir(exist_ok=True)
        path.rename(incomplete/f'{path.name}.{time.time_ns()}')
    return checkpoint(model,opt,run,data,config)


def compiled_step(model,opt,payload,config):
    from experiments.cis5180_16k.engine import train_step
    start=time.monotonic()
    compiled=train_step.lower(model,opt,*payload,config_json=json.dumps(config,sort_keys=True)).compile()
    memory=compiled.compiled.memory_analysis()
    required=memory.temp_size_in_bytes+memory.argument_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
    assert required<40*2**30
    print('COMPILED seconds',time.monotonic()-start,'memory_GiB',required/2**30,flush=True)
    return compiled


def preflight(root,route,seed,resume=False):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from .models import DeterministicPCN,inventory,forward,predict
    from experiments.cis5180_16k.data import Data
    from experiments.cis5180_16k.engine import optimizer,device_batch,sync,state_hash,restore,payload_hash,serial
    from experiments.cis5180_16k.chamfer import chamfer
    from src.flow3d.evaluation.metrics import chamfer_distance
    run=Path(root)/'preflight'/f'CIS5180_det_preflight_seed{seed}'
    config=config_for(root,seed)
    run.mkdir(parents=True,exist_ok=True)
    if not (run/'config.json').exists():atomic(run/'config.json',config)
    else:assert read(run/'config.json')==config
    data=Data(config,verify=True);assert len(data.pairs)==45416
    model=DeterministicPCN(seed);opt,schedule=optimizer(model,config)
    initial_hash=state_hash(model)
    assert initial_hash==state_hash(DeterministicPCN(seed))
    counts=inventory(model);assert counts['total_trainable']==7024963 and counts['dormant']==0
    if resume:
        ref=read(run/'reference_step3.json');restore(model,opt,run,run/'checkpoints/update_00000002',data,config)
        payload,_=device_batch(data,model,config);assert payload_hash(payload)==ref['payload_step3_sha256']
        compiled=compiled_step(model,opt,payload,config);metrics=compiled(model,opt,*payload);sync(model,opt,metrics)
        assert state_hash(model)==ref['model_sha256']
        assert state_hash(opt)==ref['optimizer_sha256']
        assert data.cursor(int(model.presentations[...]),4)==ref['cursor']
        assert serial(metrics)==ref['metrics']
        assert os.getpid()!=ref['PID']
        atomic(run/'PASS.json',dict(status='PASS',UTC=utc(),seed=seed,parameters=counts,
            GPU=seed,fresh_process_exact_model_optimizer_RNG_cursor_and_metrics=True,
            same_seed_fresh_initialization=True,initial_model_sha256=initial_hash,
            checkpoint_resume_from=2,exact_next_update=3,source_CVAE_weights_loaded=False,
            checks=read(run/'checks.json')))
        print('PREFLIGHT_FRESH_PROCESS_EXACT_RESUME_PASS',seed,flush=True);return
    assert not latest_complete(run),'Preflight creation already exists; use fresh-process resume'
    payload,_=device_batch(data,model,config);p,m,target,_=payload
    coarse,dense=forward(model,p,m)
    assert coarse.shape==(4,1024,3) and dense.shape==(4,16384,3) and dense.dtype==jnp.float32
    objective=nnx.jit(nnx.value_and_grad(lambda x:x.loss(p,m,target,x.key[...],config)[0]))
    value,gradient=objective(model);jax.block_until_ready((value,gradient))
    norms={k:float(sum(np.square(np.asarray(x)).sum(dtype=np.float64) for x in jax.tree.leaves(v))) for k,v in gradient.items()}
    assert np.isfinite(float(value)) and all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(gradient))
    assert set(norms)=={'encoder','condition_adapter','coarse_decoder','folding_decoder'} and all(x>0 for x in norms.values()),norms
    mask=np.asarray(m[:1]).copy();mask[:,1024:]=False
    original=np.asarray(p[:1]).copy();changed=original.copy();changed[~mask]=10000
    pred=np.asarray(predict(model,jnp.asarray(original),jnp.asarray(mask)))
    assert np.array_equal(pred,np.asarray(predict(model,jnp.asarray(changed),jnp.asarray(mask))))
    assert np.array_equal(pred,np.asarray(predict(model,jnp.asarray(original),jnp.asarray(mask))))
    # Independent dense reference: no ties, Euclidean/squared directional normalization and gradients.
    rng=np.random.default_rng(5180);aa=rng.normal(size=(1,7,3)).astype('f');bb=rng.normal(size=(1,11,3)).astype('f')
    for kind,key in [('l1','chamfer_l1'),('l2','chamfer_l2')]:
        f=lambda x:chamfer(x,jnp.asarray(bb),kind,3,4)
        def dense_reference(x):
            distance=jnp.square(x[:,:,None]-jnp.asarray(bb)[:,None]).sum(-1)
            if kind=='l1':distance=jnp.sqrt(distance)
            return .5*(distance.min(-1).mean()+distance.min(-2).mean())
        val,grad=jax.value_and_grad(f)(jnp.asarray(aa))
        assert abs(float(val)-chamfer_distance(aa[0],bb[0])[key])<1e-6
        np.testing.assert_allclose(grad,jax.grad(dense_reference)(jnp.asarray(aa)),rtol=2e-5,atol=2e-6)
    atomic(run/'checks.json',dict(shapes=[list(coarse.shape),list(dense.shape)],finite_loss_and_all_gradients=True,
        gradient_squared_norms=norms,masked_padding_exact=True,deterministic_inference_exact=True,
        canonical_loss_and_dense_reference_gradient=True,no_GT_argument_in_predict=True,
        data_order_seed=seed,LR_horizon=60000,batch=4,training_pairs=45416))
    save(model,opt,run,data,config);compiled=compiled_step(model,opt,payload,config)
    hashes=[]
    for step in range(3):
        payload,_=device_batch(data,model,config)
        ph=payload_hash(payload)
        metrics=compiled(model,opt,*payload);sync(model,opt,metrics);assert bool(metrics['finite'])
        assert int(model.updates[...])==step+1
        hashes.append(state_hash(model))
        if step==1:save(model,opt,run,data,config)
    assert hashes[-1]!=initial_hash and hashes[1]!=hashes[0]
    atomic(run/'reference_step3.json',dict(PID=os.getpid(),model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),
        cursor=data.cursor(int(model.presentations[...]),4),payload_step3_sha256=ph,metrics=serial(metrics)))
    print('PREFLIGHT_CREATE_PASS',seed,counts,flush=True)


def training(root,route,seed):
    import numpy as np
    from .models import DeterministicPCN,inventory
    from .evaluation import det_validation
    from experiments.cis5180_16k.data import Data
    from experiments.cis5180_16k.engine import optimizer,device_batch,sync,state_hash,restore,serial
    config=config_for(root,seed);run=run_dir(root,seed);run.mkdir(parents=True,exist_ok=True)
    if (run/'SUCCESS.json').exists():return
    assert read(Path(root)/'preflight'/f'CIS5180_det_preflight_seed{seed}'/'PASS.json')['status']=='PASS'
    if not (run/'config.json').exists():atomic(run/'config.json',config)
    else:assert read(run/'config.json')==config
    data=Data(config,verify=True);assert len(data.pairs)==45416
    model=DeterministicPCN(seed);opt,schedule=optimizer(model,config);latest=latest_complete(run)
    if latest:
        restore(model,opt,run,latest['path'],data,config)
    else:
        initialization=dict(training_seed=seed,fresh=True,pretrained=False,CVAE_checkpoint_loaded=False,
            model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),parameters=inventory(model))
        if (run/'initialization.json').exists():assert read(run/'initialization.json')==initialization
        else:atomic(run/'initialization.json',initialization)
        assert initialization['model_sha256']==read(Path(root)/'preflight'/f'CIS5180_det_preflight_seed{seed}'/'PASS.json')['initial_model_sha256']
        latest=save(model,opt,run,data,config)
    first=int(model.updates[...]);horizon=config['horizon']
    def validation():
        summary=det_validation(model,data,config,run,route)
        atomic(run/'last_validation.json',summary)
        if not (run/'best.json').exists() or summary['chamfer_l1']<read(run/'best.json')['validation']['chamfer_l1']:
            atomic(run/'best.json',dict(checkpoint=latest,validation=summary,
                selection='Minimum scheduled100-car deterministic fullGT16K CD-L1; earliest update wins ties'))
        print('VALIDATION',seed,int(model.updates[...]),summary['chamfer_l1'],flush=True)
        return summary
    if first in config['validation_updates']:validation()
    stage_status(route,phase='E2_compiling',training_seed=seed,update=first,horizon=horizon,run=str(run),latest_checkpoint=latest['path'])
    payload,_=device_batch(data,model,config);compiled=compiled_step(model,opt,payload,config)
    logpath=run/f'metrics_attempt_{os.getpid()}_{time.time_ns()}.jsonl';recent=[];start=time.monotonic()
    with logpath.open('x',buffering=1) as log:
        for step in range(first,horizon):
            t=time.monotonic();payload,loading=device_batch(data,model,config)
            metrics=compiled(model,opt,*payload);sync(model,opt,metrics)
            if not bool(metrics['finite']):
                atomic(run/f'NONFINITE_{time.time_ns()}.json',dict(update=step,metrics=serial(metrics),UTC=utc()))
                raise FloatingPointError('Nonfinite training: no automatic retry')
            assert int(model.updates[...])==int(opt.step[...])==step+1
            row=dict(UTC=utc(),step=step+1,pairs=int(model.presentations[...]),learning_rate=float(schedule(step)),
                     **loading,**serial(metrics),end_to_end_seconds=time.monotonic()-t)
            log.write(json.dumps(row)+'\n');recent.append(row['end_to_end_seconds'])
            if (step+1)%10==0 or step==first:
                mean=float(np.mean(recent[-100:]));stage_status(route,phase='E2_training',training_seed=seed,
                    update=step+1,horizon=horizon,metrics_log=str(logpath),last_metrics=row,seconds_per_update=mean,
                    latest_checkpoint=latest['path'])
                print('TRAIN',seed,step+1,'loss',row['loss'],'seconds',row['end_to_end_seconds'],flush=True)
            if (step+1)%1000==0:
                if shutil.disk_usage(root).free<8*2**30:raise OSError(errno.ENOSPC,'Disk reserve below8GiB')
                latest=save(model,opt,run,data,config)
                stage_status(route,update=step+1,latest_checkpoint=latest['path'])
                if step+1 in config['validation_updates']:validation()
    atomic(run/'final.json',latest)
    best=read(run/'best.json')['checkpoint']
    restore(model,opt,run,best['path'],data,config)
    selected=det_validation(model,data,config,run,route,export_records=True)
    atomic(run/'selected_evaluation.json',selected)
    atomic(run/'SUCCESS.json',dict(UTC=utc(),training_seed=seed,completed_updates=60000,pair_presentations=240000,
        final_checkpoint=latest['path'],selected_checkpoint=best['path'],selected_evaluation=selected,
        inference_seed=None,parameters=inventory(model),this_attempt_training_wall_seconds=time.monotonic()-start))
    stage_status(route,phase='E2_complete',update=60000,selected_checkpoint=best['path'])


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','preflight-resume','train','E1','E3'])
    p.add_argument('--root',default=str(DEFAULT));p.add_argument('--gpu',type=int,required=True);p.add_argument('--seed',type=int)
    args=p.parse_args();root=Path(args.root).resolve();route=root/f'GPU{args.gpu}'
    try:
        verify_frozen(root);placement=verify_gpu(args.gpu)
        stage_status(route,phase='initializing',stage=args.stage,training_seed=args.seed,placement=placement)
        if args.stage.startswith('preflight'):preflight(root,route,args.seed,args.stage=='preflight-resume')
        elif args.stage=='train':training(root,route,args.seed)
        elif args.stage=='E1':
            from .evaluation import prior_experiment
            prior_experiment(root,route)
        else:
            from .evaluation import conditioning_experiment
            conditioning_experiment(root,route)
    except BaseException as error:
        traceback.print_exc()
        recoverable=isinstance(error,OSError) and error.errno in [errno.EINTR,errno.EAGAIN,errno.ETIMEDOUT,errno.ECONNRESET]
        failure=dict(UTC=utc(),PID=os.getpid(),stage=args.stage,seed=args.seed,error=repr(error),
                     traceback=traceback.format_exc(),recoverable=recoverable)
        atomic(route/f'failure_{time.time_ns()}.json',failure)
        stage_status(route,phase='failed',failure=failure)
        sys.exit(75 if recoverable else 2)


if __name__=='__main__':main()
