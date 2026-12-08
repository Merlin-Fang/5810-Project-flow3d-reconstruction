"""Full-budget worker: unchanged model/loss/update, durable checkpoint boundaries."""
import argparse,os,signal,sys,time,json,traceback,errno,math
from pathlib import Path
from .common import ROOT,FLAGS,read,atomic,utc,digest,launch_hashes,verify_launch_sources
STOP=False
def stop_request(*_):
    global STOP
    STOP=True

def verify(root):
    from experiments.cis5180_16k.integrity import verify_sources
    verify_sources();manifest=read(root/'manifest.json')
    verify_launch_sources(root)
    assert os.environ['XLA_FLAGS']==FLAGS and os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ['2','3']
    from experiments.cis5180_16k.runtime import verify_gpu
    return verify_gpu(int(os.environ['CUDA_VISIBLE_DEVICES']))

def status(route,**values):
    p=route/'worker_status.json';old=read(p) if p.exists() else {}
    old.update(values);old.update(pid=os.getpid(),heartbeat_UTC=utc());atomic(p,old)

def safe_checkpoint(model,opt,run,data,config):
    from experiments.cis5180_16k.engine import checkpoint,state_hash
    update=int(model.updates[...]);path=run/'checkpoints'/f'update_{update:08d}'
    if path.exists():
        if (path/'receipt.json').is_file():
            receipt=read(path/'receipt.json');assert receipt['config_sha256']==digest(run/'config.json')
            assert receipt['model_sha256']==state_hash(model) and receipt['optimizer_sha256']==state_hash(opt)
            atomic(run/'latest.json',receipt);return receipt
        quarantine=run/'incomplete_checkpoints';quarantine.mkdir(exist_ok=True)
        path.rename(quarantine/f'{path.name}_{time.time_ns()}')
    return checkpoint(model,opt,run,data,config)

def find_latest(run):
    complete=[]
    for p in (run/'checkpoints').glob('update_*'):
        if (p/'receipt.json').is_file() and (p/'state/_CHECKPOINT_METADATA').is_file():complete.append(read(p/'receipt.json'))
    if not complete:return None
    receipt=max(complete,key=lambda r:r['updates']);atomic(run/'latest.json',receipt);return receipt

def evaluate_model(model,data,config,run,route,seed=2026,coarse_val=None):
    import numpy as np,jax
    from scipy.spatial import cKDTree
    from experiments.cis5180_16k.models import sample
    from experiments.cis5180_16k.rfnet import sample_rf
    from experiments.cis5180_16k.inference import posterior_diagnostic,key_for
    from experiments.cis5180_16k.engine import state_hash
    from src.flow3d.evaluation.metrics import chamfer_distance
    update=int(model.updates[...]);parent=run/'validation';parent.mkdir(exist_ok=True);out=parent/f'update_{update:08d}_seed_{seed}'
    if (out/'summary.json').exists():return read(out/'summary.json')
    if out.exists():out.rename(parent/f'{out.name}_incomplete_{time.time_ns()}')
    out.mkdir();before=state_hash(model);rows=[];clouds=[];kl=[];qm=[];sens=[];start=time.monotonic()
    for i in range(100):
        if STOP:raise InterruptedError('Stop requested during validation; checkpoint already durable')
        p,mask,gt,obj=data.validation(i);p,mask=map(jax.device_put,(p,mask));key=key_for(seed,obj)[None]
        if model.kind=='rfnet':
            coarse=jax.device_put(np.asarray(coarse_val[i:i+1]))
            pred=sample_rf(model,p,mask,key,coarse)
        else:pred=sample(model,p,mask,key)
        prediction=np.asarray(pred)[0];assert np.isfinite(prediction).all()
        reference=data.targets['val'][i] if model.kind=='fm' else gt[0]
        row=dict(object_id=obj,view=0,seed=seed,**chamfer_distance(prediction,reference))
        pd=cKDTree(reference).query(prediction,workers=1)[0];gd=cKDTree(prediction).query(reference,workers=1)[0]
        row.update(coverage_GT_within_001=float((gd<.01).mean()),coverage_GT_within_002=float((gd<.02).mean()),
            precision_within_001=float((pd<.01).mean()),coordinate_min=float(prediction.min()),coordinate_max=float(prediction.max()),coordinate_std=float(prediction.std()),
            prediction_to_target_L2=float(np.square(pd).mean()),target_to_prediction_L2=float(np.square(gd).mean()),coordinate_axis_min=prediction.min(0).tolist(),coordinate_axis_max=prediction.max(0).tolist())
        if model.kind=='rfnet':
            parent_cloud=np.asarray(coarse)[0];children=prediction.reshape(2048,8,3)
            row['mean_child_distance_from_parent']=float(np.linalg.norm(children-parent_cloud[:,None],axis=-1).mean())
            row['max_child_distance_from_parent']=float(np.linalg.norm(children-parent_cloud[:,None],axis=-1).max())
        if model.kind=='cvae':
            post,kld,q,pm,qs,ps=posterior_diagnostic(model,p,mask,jax.device_put(gt),key)
            row.update(posterior_diagnostic_CD_L1=chamfer_distance(np.asarray(post)[0],gt[0])['chamfer_l1'],KL_nats=float(np.asarray(kld).sum()),prior_std=float(np.asarray(ps).mean()),posterior_std=float(np.asarray(qs).mean()))
            kl.append(np.asarray(kld)[0]);qm.append(np.asarray(q)[0])
            if i<8:
                alternate=np.asarray(sample(model,p,mask,key_for(2027,obj)[None]))[0]
                sens.append(dict(object_id=obj,indexed_RMS=float(np.sqrt(np.square(prediction-alternate).mean())),sample_pair_CD_L1=chamfer_distance(prediction,alternate)['chamfer_l1']))
        rows.append(row);clouds.append(prediction)
        if i%10==0:status(route,phase='validation',model=model.kind,seed=config['seed'],update=update,validation_cars_completed=i+1)
    assert state_hash(model)==before
    summary=dict(model=model.kind,updates=update,seed=seed,n_objects=100,reference_points=2048 if model.kind=='fm' else 16384,
        output_points=2048 if model.kind=='fm' else 16384,mean_CD_L1=float(np.mean([x['chamfer_l1'] for x in rows])),
        mean_CD_L2=float(np.mean([x['chamfer_l2'] for x in rows])),prediction_to_target=float(np.mean([x['prediction_to_target'] for x in rows])),
        target_to_prediction=float(np.mean([x['target_to_prediction'] for x in rows])),coverage_GT_within_001=float(np.mean([x['coverage_GT_within_001'] for x in rows])),
        coverage_GT_within_002=float(np.mean([x['coverage_GT_within_002'] for x in rows])),coordinate_min=min(x['coordinate_min'] for x in rows),coordinate_max=max(x['coordinate_max'] for x in rows),
        metric='canonical half-symmetric unsquared CD-L1 / squared CD-L2, native units',prior_only_primary=True,no_best_of_K=True,wall_seconds=time.monotonic()-start,path=str(out))
    if model.kind=='cvae':summary.update(mean_posterior_CD_L1=float(np.mean([x['posterior_diagnostic_CD_L1'] for x in rows])),mean_KL_nats=float(np.mean([x['KL_nats'] for x in rows])),
        active_KL_dimensions=int((np.mean(kl,axis=0)>.01).sum()),active_posterior_mean_units=int((np.var(qm,axis=0)>.01).sum()),latent_sensitivity_first8=sens,
        latent_sensitivity_caveat='Decoder response is not proof of useful geometric uncertainty or absence of collapse')
    np.save(out/'predictions.npy',np.asarray(clouds));atomic(out/'per_car.json',rows);atomic(out/'summary.json',summary)
    return summary

def record_validation(run,summary,receipt):
    history=[read(p) for p in (run/'validation').glob('update_*_seed_2026/summary.json')]
    history.sort(key=lambda s:s['updates']);values=[s['mean_CD_L1'] for s in history]
    trend=dict(classification='insufficient_history',criterion='Last3 scheduled100car fixed-seed scores; relative range<=1% plateau, last>bestprevious*1.02 deterioration; descriptive only, no early stopping')
    if len(values)>=3:
        recent=values[-3:];trend['relative_recent_range']=(max(recent)-min(recent))/max(min(recent),1e-12)
        trend['classification']='deteriorating' if values[-1]>min(values[:-1])*1.02 else 'plateauing' if trend['relative_recent_range']<=.01 else 'still_changing'
    summary=dict(summary,trend=trend);atomic(run/'last_validation.json',summary)
    best=run/'best.json'
    if not best.exists() or summary['mean_CD_L1']<read(best)['validation']['mean_CD_L1']:
        atomic(best,dict(checkpoint=receipt,validation=summary,selection='Lowest scheduled full100car seed2026 canonicalCD-L1; earliest checkpoint wins exact ties'))
    return summary

def train(root,route,kind,seed):
    import numpy as np,jax
    from experiments.cis5180_16k.data import Data
    from experiments.cis5180_16k.engine import model_factory,optimizer,restore,train_step,device_batch,sync,state_hash,serial,inventory
    config=read(root/'configs'/f'{kind}_seed{seed}.json');assert config['launch_source_hashes']==verify_launch_sources(root)
    run=root/f'CIS5180_{kind}_seed{seed}';run.mkdir(exist_ok=True)
    if (run/'SUCCESS.json').exists():return
    if (run/'config.json').exists():assert read(run/'config.json')==config
    else:atomic(run/'config.json',config)
    data=Data(config,verify=True)
    if kind=='fm':data.attach_targets()
    coarse_val=None
    if kind=='rfnet':
        meta=data.attach_cache(config['coarse_cache'],'full');assert meta['trials']==2 and meta['distinct_pairs']==len(data.pairs)
        vm=read(root/'validation_coarse_seed0/manifest.json');assert vm['split']=='val' and vm['stage1_model_sha256']==meta['stage1_model_sha256']
        assert vm['ids']==list(data.dataset.val_ids) and digest(root/'validation_coarse_seed0/coarse.npy')==vm['coarse_sha256']
        coarse_val=np.load(root/'validation_coarse_seed0/coarse.npy',mmap_mode='r')
    model=model_factory(kind,seed,config);opt,schedule=optimizer(model,config);latest=find_latest(run)
    if latest:restore(model,opt,run,latest['path'],data,config)
    else:
        initial=dict(seed=seed,pretrained=False,model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),parameters=inventory(model))
        if (run/'initialization.json').exists():assert read(run/'initialization.json')==initial,'Fresh initialization replay mismatch'
        else:atomic(run/'initialization.json',initial)
        latest=safe_checkpoint(model,opt,run,data,config)
    first=int(model.updates[...]);horizon=config['horizon'];validation_updates=config['validation_updates']
    # Recover a crash after save but before validation/best bookkeeping.
    if first in validation_updates:
        summary=evaluate_model(model,data,config,run,route,coarse_val=coarse_val);record_validation(run,summary,latest)
    status(route,phase='compiling',model=kind,seed=seed,update=first,horizon=horizon,latest_checkpoint=latest['path'],run=str(run),remaining_updates=horizon-first)
    payload,_=device_batch(data,model,config);st=time.monotonic();compiled=train_step.lower(model,opt,*payload,config_json=json.dumps(config,sort_keys=True)).compile()
    analysis=compiled.compiled.memory_analysis();required=analysis.temp_size_in_bytes+analysis.argument_size_in_bytes+analysis.output_size_in_bytes-analysis.alias_size_in_bytes
    assert required<40*2**30,'Unsafe compiled GPU memory requirement'
    print('COMPILED',kind,seed,'seconds',time.monotonic()-st,'GiB',required/2**30,flush=True)
    logpath=run/f'metrics_attempt_{os.getpid()}_{time.time_ns()}.jsonl';elapsed=[];lastrow=None
    with logpath.open('x',buffering=1) as log:
        for step in range(first,horizon):
            if STOP:
                latest=safe_checkpoint(model,opt,run,data,config);status(route,phase='stopped',latest_checkpoint=latest['path'],update=step);raise InterruptedError('Operator stop; checkpoint saved')
            st=time.monotonic();payload,loading=device_batch(data,model,config);metrics=compiled(model,opt,*payload);sync(model,opt,metrics)
            if not bool(metrics['finite']):
                atomic(run/f'NONFINITE_{time.time_ns()}.json',dict(update=step,metrics=repr(serial(metrics)),UTC=utc()));safe_checkpoint(model,opt,run,data,config)
                raise FloatingPointError('Non-finite loss/gradient; hard stop, no automatic retry')
            assert int(model.updates[...])==int(opt.step[...])==step+1
            row=dict(step=step+1,pairs=int(model.presentations[...]),learning_rate=float(schedule(step)),**loading,**serial(metrics),end_to_end_seconds=time.monotonic()-st)
            log.write(json.dumps(row)+'\n');elapsed.append(row['end_to_end_seconds']);lastrow=row
            if (step+1)%10==0 or step==first:
                mean=float(np.mean(elapsed[-100:]));status(route,phase='training',model=kind,seed=seed,update=step+1,horizon=horizon,remaining_updates=horizon-step-1,
                    mean_recent_seconds_per_update=mean,estimated_current_stage_remaining_hours=(horizon-step-1)*mean/3600,latest_checkpoint=latest['path'],metrics_log=str(logpath),latest_training_metrics=row)
                print('TRAIN',kind,'seed',seed,'step',step+1,'loss',row['loss'],'s/update',row['end_to_end_seconds'],flush=True)
            if (step+1)%1000==0 or step+1 in validation_updates or step+1==horizon:
                import shutil
                if shutil.disk_usage(root).free<8*2**30:raise OSError(errno.ENOSPC,'Disk reserve below8GiB; hard stop before checkpoint corruption')
                latest=safe_checkpoint(model,opt,run,data,config)
                status(route,latest_checkpoint=latest['path'],update=step+1)
                if step+1 in validation_updates:
                    summary=evaluate_model(model,data,config,run,route,coarse_val=coarse_val);summary=record_validation(run,summary,latest)
                    status(route,last_validation=summary,best_checkpoint=read(run/'best.json')['checkpoint']['path'])
                    print('VALIDATION',kind,seed,step+1,summary['mean_CD_L1'],summary['trend']['classification'],flush=True)
    latest=safe_checkpoint(model,opt,run,data,config);atomic(run/'final.json',latest)
    # Additional fixed seeds score the final checkpoint independently; selection uses2026 only.
    for eval_seed in [2027,2028]:evaluate_model(model,data,config,run,route,eval_seed,coarse_val)
    atomic(run/'SUCCESS.json',dict(UTC=utc(),completed_updates=horizon,final_checkpoint=latest['path'],best_checkpoint=read(run/'best.json')['checkpoint']['path'],early_stopping=False))
    status(route,phase='stage_complete',model=kind,seed=seed,update=horizon,latest_checkpoint=latest['path'])

def generate_caches(root,route):
    import numpy as np,jax,jax.numpy as jnp
    from experiments.cis5180_16k.inference import load_run,key_for
    from experiments.cis5180_16k.models import sample
    from experiments.cis5180_16k.engine import state_hash
    from models.utils import pad_ragged
    fmrun=root/'CIS5180_fm_seed0';assert (fmrun/'SUCCESS.json').is_file()
    best=read(fmrun/'best.json');cp=Path(best['checkpoint']['path']);assert best['validation']['n_objects']==100 and best['validation']['reference_points']==2048 and best['checkpoint']['updates']>=7500
    model,_,config,data,receipt=load_run(fmrun,cp);before=state_hash(model)
    for split,outname,trials in [('train','coarse_seed0',2),('val','validation_coarse_seed0',1)]:
        out=root/outname
        if (out/'manifest.json').is_file():
            meta=read(out/'manifest.json');assert meta['stage1_model_sha256']==before and digest(out/'coarse.npy')==meta['coarse_sha256'];continue
        assert not out.exists(),'Incomplete final cache is never reused'
        working=root/(outname+'.partial');working.mkdir(exist_ok=True)
        pairs=data.pairs if split=='train' else [(x,0) for x in data.dataset.val_ids];allpairs=pairs*trials;total=len(allpairs)
        plan=dict(split=split,pairs=allpairs,trials=trials,stage1_checkpoint=str(cp),stage1_model_sha256=before,stage1_receipt_sha256=digest(cp/'receipt.json'),data_fingerprint=data.fingerprint,noise_bases=[2026+100000*t for t in range(trials)])
        plan_path=working/'plan.json'
        if plan_path.exists():assert read(plan_path)==json.loads(json.dumps(plan))
        else:atomic(plan_path,plan)
        arraypath=working/'coarse.npy';progresspath=working/'progress.json';progress=read(progresspath) if progresspath.exists() else dict(completed_batches=0,batch_checksums=[])
        dest=np.lib.format.open_memmap(arraypath,mode='r+' if arraypath.exists() else 'w+',dtype='f',shape=(total,2048,3))
        # Check every committed chunk before treating a partial cache as resumable.
        import hashlib
        for batch_index,expected in enumerate(progress['batch_checksums']):
            start=batch_index*32;assert hashlib.sha256(np.asarray(dest[start:min(start+32,total)]).tobytes()).hexdigest()==expected,'Partial cache checksum mismatch'
        for batch_index in range(progress['completed_batches'],math.ceil(total/32)):
            if STOP:raise InterruptedError('Stop requested; cache has checksum-protected progress')
            start=batch_index*32;selected=allpairs[start:start+32];n=len(selected);selected+=selected[-1:]*(32-n)
            partials=[data.dataset.example(split,obj,view=int(view)).observation for obj,view in selected];p,mask=pad_ragged(partials,width=2048,dim=3)
            trial_indices=[min((start+j)//len(pairs),trials-1) for j in range(32)]
            keys=jnp.stack([key_for(2026+100000*t,obj,int(view)) for (obj,view),t in zip(selected,trial_indices)])
            prediction=np.asarray(sample(model,jax.device_put(p),jax.device_put(mask),keys));assert prediction.shape==(32,2048,3) and np.isfinite(prediction).all()
            dest[start:start+n]=prediction[:n];dest.flush()
            with arraypath.open('rb') as f:os.fsync(f.fileno())
            progress['batch_checksums'].append(hashlib.sha256(prediction[:n].tobytes()).hexdigest());progress['completed_batches']=batch_index+1;atomic(progresspath,progress)
            status(route,phase='cache',split=split,completed_pairs=min(start+n,total),total_pairs=total,checkpoint=str(cp),model='fm',seed=0,update=receipt['updates'])
            if batch_index%25==0:print('CACHE',split,min(start+n,total),total,flush=True)
        assert before==state_hash(model)
        meta=dict(plan,purpose='full',distinct_pairs=len(pairs),coarse_points=2048,source_model='fm',stage1_seed=0,sampling='Euler50',
            stage1_run=str(fmrun),stage1_updates=receipt['updates'],stage1_completed_budget=60000,coarse_sha256=digest(arraypath),
            oracle_GT_used_by_generator=False,stage1_frozen=True,batch_checksums=progress['batch_checksums'],noise_seed='2026+100000*trial, SHA256 object/view keys')
        if split=='val':meta['ids']=list(data.dataset.val_ids)
        atomic(working/'manifest.json',meta);del dest;working.rename(out)
    atomic(root/'cache_SUCCESS.json',dict(UTC=utc(),checkpoint=str(cp),trials=2,training_pairs=len(data.pairs),training_predictions=2*len(data.pairs)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--route',required=True);p.add_argument('--stage',choices=['train','cache'],required=True);p.add_argument('--model');p.add_argument('--seed',type=int,default=0);args=p.parse_args()
    root=Path(args.root).resolve();route=root/args.route
    signal.signal(signal.SIGHUP,signal.SIG_IGN);signal.signal(signal.SIGTERM,stop_request);signal.signal(signal.SIGINT,stop_request)
    try:
        placement=verify(root);status(route,phase='initializing',stage=args.stage,model=args.model,seed=args.seed,placement=placement)
        if args.stage=='train':train(root,route,args.model,args.seed)
        else:generate_caches(root,route)
    except BaseException as error:
        traceback.print_exc();recoverable=isinstance(error,InterruptedError) or isinstance(error,OSError) and error.errno in [errno.EINTR,errno.EAGAIN,errno.ETIMEDOUT,errno.ECONNRESET]
        record=dict(UTC=utc(),pid=os.getpid(),stage=args.stage,model=args.model,seed=args.seed,error=repr(error),traceback=traceback.format_exc(),recoverable=recoverable)
        atomic(route/f'failure_{time.time_ns()}.json',record);status(route,phase='interrupted' if recoverable else 'failed',last_failure=record)
        sys.exit(75 if recoverable else 2)

if __name__=='__main__':main()
