"""Bounded frozen-state GPU probes, separate from pilot optimization trajectories."""
from pathlib import Path
from functools import partial
import json,time,os
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from .data import ROOT,Data,read,write
from .engine import model_factory,optimizer,train_step,sync,state_hash,serial,resolved_config
from .models import inventory,sample
from .chamfer import chamfer


def timed(call,warmup=2,repetitions=5):
    for _ in range(warmup):jax.block_until_ready(call())
    times=[]
    for _ in range(repetitions):
        start=time.perf_counter();result=call();jax.block_until_ready(result);times.append(time.perf_counter()-start)
    return dict(seconds=times,mean=float(np.mean(times)),median=float(np.median(times))),result


@partial(nnx.jit,static_argnames=('config_json',))
def loss_gradient(model,p,mask,target,coarse,config_json):
    config=json.loads(config_json)
    def f(m):
        if m.kind=='rfnet':return m.loss(p,mask,target,m.key[...],config,coarse)
        return m.loss(p,mask,target,m.key[...],config)
    return nnx.value_and_grad(f,has_aux=True)(model)


def model_benchmark(kind,base,out,tiles=None,cache=None,repetitions=5):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    config=resolved_config(base,kind,0,'pilot',cache)
    config['xla_flags']=os.environ.get('XLA_FLAGS','')
    if tiles:config['chamfer'].update(query_tile=tiles[0],reference_tile=tiles[1])
    data=Data(config,verify=True)
    if kind=='fm':data.attach_targets()
    if kind=='rfnet':data.attach_cache(cache,'pilot')
    model=model_factory(kind,0);opt,_=optimizer(model,config);before=state_hash(model)
    payload=tuple(jax.device_put(x) if x is not None else None for x in data.batch(0,config['batch_size'],kind))
    cj=json.dumps(config,sort_keys=True)
    st=time.perf_counter();grad_fn=loss_gradient.lower(model,*payload,cj).compile();grad_compile=time.perf_counter()-st
    gmem=grad_fn.compiled.memory_analysis()
    if gmem.temp_size_in_bytes+gmem.argument_size_in_bytes+gmem.output_size_in_bytes-gmem.alias_size_in_bytes>40*2**30:raise RuntimeError('Gradient compilation exceeds40GiB execution guard')
    execute=time.perf_counter()
    (loss,metrics),grad=grad_fn(model,*payload);jax.block_until_ready(grad)
    gradient_execution=time.perf_counter()-execute
    gradient=np.concatenate([np.asarray(v).ravel() for v in jax.tree.leaves(grad)])
    assert np.isfinite(gradient).all() and state_hash(model)==before
    np.save(out/'gradient.npy',gradient)
    write(out/'gradient_probe.json',dict(status='PASS',loss=float(loss),metrics=serial(metrics),gradient_compile_seconds=grad_compile,
        gradient_execution_seconds=gradient_execution,full_gradient_L2=float(np.linalg.norm(gradient.astype(float))),actual_XLA_FLAGS=os.environ.get('XLA_FLAGS','')))
    # Real model+loss+backward+Adam, repeatedly restored to an identical state.
    st=time.perf_counter();compiled=train_step.lower(model,opt,*payload,config_json=cj).compile();compilation=time.perf_counter()-st
    memory=compiled.compiled.memory_analysis();peak_est=memory.temp_size_in_bytes+memory.argument_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
    write(out/'compiled_before_execution.json',dict(memory=str(memory),estimated_bytes=peak_est,compile_seconds=compilation))
    (out/'compiled_update.hlo.txt').write_text(compiled.compiled.as_text())
    if peak_est>40*2**30:raise RuntimeError(f'Compiled peak {peak_est/2**30:.2f}GiB exceeds safe execution guard')
    # NNX0.12 state() contains live Variable references. A pure dictionary keeps
    # immutable device-array values rather than aliases to subsequently mutated variables.
    ms,opt_snapshot=nnx.to_pure_dict(nnx.state(model)),nnx.to_pure_dict(nnx.state(opt));initial_opt=state_hash(opt)
    times=[];first_metrics=None;first_hashes=None
    for i in range(repetitions+2):
        model_state,opt_state=nnx.state(model),nnx.state(opt)
        nnx.replace_by_pure_dict(model_state,ms);nnx.replace_by_pure_dict(opt_state,opt_snapshot)
        nnx.update(model,model_state);nnx.update(opt,opt_state)
        assert state_hash(model)==before and state_hash(opt)==initial_opt,'Benchmark inputs were not reset'
        jax.block_until_ready((nnx.state(model),nnx.state(opt)))
        st=time.perf_counter();result=compiled(model,opt,*payload);sync(model,opt,result);elapsed=time.perf_counter()-st
        assert bool(result['finite'])
        if first_metrics is None:first_metrics=serial(result);first_hashes=(state_hash(model),state_hash(opt))
        else:assert serial(result)==first_metrics and (state_hash(model),state_hash(opt))==first_hashes,'Within-process full-update replay failed'
        if i>=2:times.append(elapsed)
    write(out/'results.json',dict(status='PASS',model=kind,batch=config['batch_size'],parameters=inventory(model),initial_model_hash=before,
        loss=float(loss),loss_metrics=serial(metrics),gradient_L2=float(np.linalg.norm(gradient.astype(float))),config=config,
        gradient_compile_seconds=grad_compile,update_compile_seconds=compilation,compiled_memory=str(memory),estimated_compiled_bytes=peak_est,
        update_seconds=times,mean_update_seconds=float(np.mean(times)),repetitions=repetitions,within_process_bitwise_replay=True,
        full_update_metrics=first_metrics,post_update_model_hash=first_hashes[0],post_update_optimizer_hash=first_hashes[1],
        dtype='float32',timing_boundary='resident inputs, full forward+loss+backward+Adam+all-state synchronization; no data loading/checkpoint I/O',
        no_optimization_trajectory=True,JAX_memory=jax.devices()[0].memory_stats()))
    print('MODEL BENCHMARK PASS',kind,'s/update',float(np.mean(times)),'memory_GiB',peak_est/2**30,flush=True)


def loss_benchmark(base,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);config=resolved_config(base,'cvae',0,'pilot');data=Data(config,verify=True)
    _,_,target,_=data.batch(0,4,'cvae');target=jax.device_put(target)
    prediction=target+.05*jax.random.normal(jax.random.PRNGKey(518016),target.shape)
    results=[]
    for qt,rt in [(128,512),(256,1024),(512,2048),(1024,2048)]:
        fn=jax.jit(jax.value_and_grad(lambda p,q:chamfer(p,q,'l1',qt,rt)))
        st=time.perf_counter();compiled=fn.lower(prediction,target).compile();compile_time=time.perf_counter()-st
        timing,(loss,gradient)=timed(lambda:compiled(prediction,target))
        assert np.isfinite(np.asarray(gradient)).all()
        np.save(out/f'gradient_{qt}_{rt}.npy',np.asarray(gradient))
        results.append(dict(query_tile=qt,reference_tile=rt,loss=float(loss),compile_seconds=compile_time,**timing,memory=str(compiled.memory_analysis())))
        print('LOSS',qt,rt,'s',timing['mean'],flush=True)
    write(out/'results.json',dict(status='PASS',batch=4,points=16384,GT_points=16384,kind='canonical unsquared half-symmetric Chamfer',results=results))


def inventory_and_paths(base,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);records={}
    for kind in ['cvae','fm','rfnet']:
        hashes=[];per_module={};counts=None
        for seed in [0,1,2]:
            model=model_factory(kind,seed);hashes.append(state_hash(model,True))
            if seed==0:
                counts=inventory(model);per_module={k:int(sum(v.size for v in jax.tree.leaves(s))) for k,s in nnx.state(model,nnx.Param).items()}
        assert len(set(hashes))==3
        same=model_factory(kind,0);assert state_hash(same,True)==hashes[0]
        records[kind]=dict(counts=counts,per_module=per_module,parameter_hashes_by_seed=hashes,same_seed_exact_init=True,no_pretrained_load=True)
        print('PARAMETERS',kind,counts,flush=True)
    # Inference uses no posterior: poison every training-only parameter.
    config=resolved_config(base,'cvae',0,'pilot');data=Data(config,verify=True);p,mask,gt,obj=data.validation(0)
    p,mask=map(jax.device_put,(p,mask));model=model_factory('cvae',0);key=jax.random.PRNGKey(2026)
    before=np.asarray(sample(model,p,mask,key));post1=nnx.state(model.posterior_encoder);post2=nnx.state(model.posterior)
    nnx.update(model.posterior_encoder,jax.tree.map(lambda x:jnp.full_like(x,jnp.nan),post1))
    nnx.update(model.posterior,jax.tree.map(lambda x:jnp.full_like(x,jnp.nan),post2))
    after=np.asarray(sample(model,p,mask,key));np.testing.assert_array_equal(before,after)
    assert before.shape==(1,16384,3) and np.isfinite(before).all()
    records['prior_no_GT_leakage']=dict(poisoned_all_posterior_parameters_to_NaN=True,prior_predictions_bitwise_unchanged=True,object_id=obj,shape=list(before.shape))
    write(out/'parameters_and_initialization.json',dict(status='PASS',**records))
