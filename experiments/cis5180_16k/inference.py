"""Prior-only completion, train-only generated caches, and independent evaluation."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from .data import ROOT,Data,read,write,digest
from .engine import model_factory,optimizer,restore,state_hash,serial
from .models import sample,gaussian,kl_diagonal
from .rfnet import sample_rf
from src.flow3d.evaluation.metrics import chamfer_distance


def key_for(seed,obj,view=0):
    value=int.from_bytes(hashlib.sha256(f'{obj}|view{view}'.encode()).digest()[:4],'little')
    return jax.random.fold_in(jax.random.PRNGKey(seed),value)


def load_run(run,checkpoint=None):
    run=Path(run).resolve();config=read(run/'config.json');data=Data(config,verify=True)
    if config['model']=='fm':data.attach_targets()
    if config['model']=='rfnet':data.attach_cache(config['coarse_cache'],config['purpose'])
    model=model_factory(config['model'],config['seed'],config);opt,_=optimizer(model,config)
    cp=Path(checkpoint) if checkpoint else Path(read(run/'latest.json')['path'])
    receipt=restore(model,opt,run,cp,data,config)
    return model,opt,config,data,receipt


def generated_cache(run,out,limit=128,trials=1,purpose='pilot'):
    model,opt,config,data,receipt=load_run(run);assert model.kind=='fm'
    if purpose=='full':assert int(model.updates[...])>=config['horizon'],'Full cache requires the appropriate completed Stage-1 model'
    n=len(data.pairs) if purpose=='full' else min(limit,len(data.pairs))
    if purpose=='pilot' and n>256:raise ValueError('Bound pilot coarse cache to256 training pairs')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);before=state_hash(model)
    source=data.order(0,n);pairs=[data.pairs[i] for i in source];all_pairs=pairs*trials
    dest=np.lib.format.open_memmap(out/'coarse.npy',mode='w+',dtype='f',shape=(len(all_pairs),2048,3))
    batch=32;timings=[];compile_seconds=None;elapsed=time.perf_counter()
    for trial in range(trials):
        for start in range(0,n,batch):
            selected=pairs[start:start+batch];count=len(selected)
            if count<batch:selected+=selected[-1:]*(batch-count)
            from models.utils import pad_ragged
            st=time.perf_counter();p,mask=pad_ragged([data.dataset.example('train',obj,view=int(view)).observation for obj,view in selected],width=2048,dim=3)
            keys=jnp.stack([key_for(2026+10000*config['seed']+100000*trial,obj,int(view)) for obj,view in selected]);p,mask=map(jax.device_put,(p,mask))
            if compile_seconds is None:
                t=time.perf_counter();compiled=sample.lower(model,p,mask,keys).compile();compile_seconds=time.perf_counter()-t
                warm=compiled(model,p,mask,keys);jax.block_until_ready(warm);st=time.perf_counter()
            prediction=np.asarray(compiled(model,p,mask,keys));assert prediction.shape==(batch,2048,3) and np.isfinite(prediction).all()
            dest[trial*n+start:trial*n+start+count]=prediction[:count]
            timings.append(dict(trial=trial,start=start,pairs=count,seconds=time.perf_counter()-st))
    dest.flush();assert before==state_hash(model)
    # One explicit oracle distinction check; no GT enters the generator above.
    gt=data.targets['train'][data.rows[pairs[0][0]]]
    assert not np.array_equal(dest[0],gt)
    write(out/'manifest.json',dict(purpose=purpose,split='train',data_fingerprint=data.fingerprint,pairs=all_pairs,distinct_pairs=n,trials=trials,
        coarse_points=2048,source_model='fm',stage1_seed=config['seed'],sampling='Euler50',noise_seed='2026+10000*seed+100000*trial, SHA256 object/view keys',
        stage1_checkpoint=receipt['path'],stage1_run=str(Path(run).resolve()),stage1_updates=receipt['updates'],stage1_model_sha256=before,
        stage1_receipt_sha256=digest(Path(receipt['path'])/'receipt.json'),coarse_sha256=digest(out/'coarse.npy'),compile_seconds=compile_seconds,
        wall_seconds=time.perf_counter()-elapsed,batch_timings=timings,oracle_GT_used_by_generator=False,stage1_frozen=True))
    print('Generated train-only coarse cache',len(all_pairs),'pairs from Stage-1 update',receipt['updates'],flush=True)


@nnx.jit
def posterior_diagnostic(model,p,mask,gt,key):
    c=model.condition(p,mask);pm,pl=model.prior(c);qm,ql=model.posterior_parameters(c,gt)
    coarse,fine=model.decode(c,gaussian(qm,ql,key))
    return fine,kl_diagonal(qm,ql,pm,pl),qm,pm,jnp.exp(.5*ql),jnp.exp(.5*pl)


def evaluate(run,out,n=8,seed=2026):
    model,opt,config,data,receipt=load_run(run);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    before=state_hash(model);stage1=None
    if model.kind=='rfnet':
        meta=data.cache[0];stage1,_,_,_,_=load_run(meta['stage1_run'],meta['stage1_checkpoint']);source_hash=state_hash(stage1)
        assert source_hash==meta['stage1_model_sha256']
    rows=[];clouds=[];post_clouds=[];qm_all=[];kl_all=[];timings=[];stage1_timings=[];refiner_timings=[];compile_seconds=None;stage1_compile_seconds=0.
    n=min(n,len(data.dataset.val_ids));start=time.perf_counter()
    for index in range(n):
        p,mask,gt,obj=data.validation(index);p,mask,gt=map(jax.device_put,(p,mask,gt));key=key_for(seed,obj)[None]
        if model.kind=='rfnet':
            if index==0:
                st=time.perf_counter();warm=sample(stage1,p,mask,key);jax.block_until_ready(warm);stage1_compile_seconds=time.perf_counter()-st
            st=time.perf_counter();coarse=sample(stage1,p,mask,key);jax.block_until_ready(coarse);stage1_timings.append(time.perf_counter()-st)
            call=lambda:sample_rf(model,p,mask,key,coarse)
        else:call=lambda:sample(model,p,mask,key)
        if compile_seconds is None:
            st=time.perf_counter();warm=call();jax.block_until_ready(warm);compile_seconds=time.perf_counter()-st
        st=time.perf_counter();prediction=np.asarray(call());seconds=time.perf_counter()-st
        if model.kind=='rfnet':refiner_timings.append(seconds);seconds+=stage1_timings[-1]
        timings.append(seconds)
        assert prediction.shape==(1,2048 if model.kind=='fm' else 16384,3) and np.isfinite(prediction).all()
        full_gt=np.asarray(gt)[0];reference=data.targets['val'][index] if model.kind=='fm' else full_gt
        scores=chamfer_distance(prediction[0],reference);row=dict(object_id=obj,view=0,seed=seed,**scores,
            full_GT_CD_L1=chamfer_distance(prediction[0],full_gt)['chamfer_l1'],prediction_coordinate_min=float(prediction.min()),prediction_coordinate_max=float(prediction.max()),prediction_std=float(prediction.std()))
        if model.kind=='cvae':
            post,kld,qm,pm,qs,ps=posterior_diagnostic(model,p,mask,gt,key)
            post=np.asarray(post);post_clouds.append(post[0]);qm_all.append(np.asarray(qm)[0]);kl_all.append(np.asarray(kld)[0])
            row.update(posterior_diagnostic_CD_L1=chamfer_distance(post[0],full_gt)['chamfer_l1'],KL_nats=float(np.asarray(kld).sum()),
                prior_std=float(np.asarray(ps).mean()),posterior_std=float(np.asarray(qs).mean()))
        rows.append(row);clouds.append(prediction[0])
    assert before==state_hash(model)
    if stage1:assert source_hash==state_hash(stage1)
    np.save(out/'predictions.npy',np.array(clouds));write(out/'per_car.json',rows)
    summary=dict(n_objects=n,seed=seed,model=model.kind,checkpoint=receipt['path'],checkpoint_updates=receipt['updates'],sampling='conditional prior' if model.kind=='cvae' else 'Euler50' if model.kind=='fm' else 'frozen Euler50 FM + RFNet',
        output_points=clouds[0].shape[0],reference_points=2048 if model.kind=='fm' else 16384,
        mean_CD_L1=float(np.mean([r['chamfer_l1'] for r in rows])),mean_CD_L2=float(np.mean([r['chamfer_l2'] for r in rows])),
        inference_seconds_per_car=timings,mean_inference_seconds=float(np.mean(timings)),first_compile_and_warm_call_seconds=compile_seconds,total_wall_seconds=time.perf_counter()-start,
        no_best_of_selection=True,posterior_used_for_primary_inference=False,model_parameters_unchanged=True,
        early_pilot_quality_not_representative_of_full_training=True)
    if model.kind=='cvae':
        np.save(out/'posterior_diagnostic_predictions.npy',np.array(post_clouds));summary.update(mean_posterior_diagnostic_CD_L1=float(np.mean([r['posterior_diagnostic_CD_L1'] for r in rows])),
            mean_KL_nats=float(np.mean([r['KL_nats'] for r in rows])),active_dimensions_mean_KL_gt_001=int((np.mean(kl_all,axis=0)>.01).sum()),
            active_units_posterior_mean_variance_gt_001=int((np.var(qm_all,axis=0)>.01).sum()),diagnostic_sample_size=n)
    if model.kind=='rfnet':summary.update(mean_Stage1_inference_seconds=float(np.mean(stage1_timings)),mean_RFNet_inference_seconds=float(np.mean(refiner_timings)),Stage1_first_compile_and_warm_call_seconds=stage1_compile_seconds)
    write(out/'summary.json',summary);print('EVALUATED',model.kind,summary,flush=True)
    return summary
