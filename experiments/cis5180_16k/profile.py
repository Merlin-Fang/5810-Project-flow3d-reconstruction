"""Separate frozen component measurements; timings are not assumed additive."""
from pathlib import Path
import json,time
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from .engine import state_hash,serial,sync
from .inference import load_run,key_for
from .audit import timed,loss_gradient
from .models import sample
from .rfnet import sample_rf
from .chamfer import chamfer
from .geometry import pyramid
from .data import write


@nnx.jit
def forward(model,p,mask,gt,coarse):
    if model.kind=='cvae':return model.training_forward(p,mask,gt,model.key[...])
    if model.kind=='rfnet':return model.forward(coarse,p,mask)
    from models.coarse_conditioning_fm import training_path
    _,t,x,u,_,_=training_path(gt,*jax.random.split(model.key[...],3))
    return model.field(x,t,model.condition(p,mask)),u


@nnx.jit
def optimizer_only(model,opt,grad):opt.update(model,grad);return opt.step[...]


def reset(module,pure):
    state=nnx.state(module);nnx.replace_by_pure_dict(state,pure);nnx.update(module,state)


def profile(run,out,repetitions=10):
    model,opt,config,data,receipt=load_run(run);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    before=state_hash(model);opt_before=state_hash(opt);mp=nnx.to_pure_dict(nnx.state(model));op=nnx.to_pure_dict(nnx.state(opt))
    host=data.batch(0,config['batch_size'],model.kind);payload=tuple(jax.device_put(x) if x is not None else None for x in host);jax.block_until_ready(payload)
    timings={};compile_times={};cost={}
    start=time.perf_counter();fwd=forward.lower(model,*payload).compile();compile_times['forward']=time.perf_counter()-start
    timings['forward'],output=timed(lambda:fwd(model,*payload),repetitions=repetitions);cost['forward']=fwd.compiled.cost_analysis()
    if model.kind=='cvae':
        beta=config['kl_weight']*min(1.,(int(model.updates[...])+1)/config['kl_warmup'])
        def loss_only(output,y):
            coarse,fine,kld,parameters=output
            return chamfer(coarse,y,**config['chamfer'])+config['dense_weight']*chamfer(fine,y,**config['chamfer'])+beta*kld.sum(-1).mean()
    elif model.kind=='rfnet':loss_only=lambda output,y:chamfer(output[1],y,**config['chamfer'])
    else:loss_only=lambda output,y:jnp.square(output[0]-output[1]).mean()
    start=time.perf_counter();loss_fn=jax.jit(loss_only).lower(output,payload[2]).compile();compile_times['loss_only']=time.perf_counter()-start
    timings['loss_only'],loss=timed(lambda:loss_fn(output,payload[2]),repetitions=repetitions)
    graph,params,rest=nnx.split(model,nnx.Param,...)
    def pure_loss(params,rest,p,mask,y,coarse):
        m=nnx.merge(graph,params,rest)
        return (m.loss(p,mask,y,m.key[...],config,coarse) if m.kind=='rfnet' else m.loss(p,mask,y,m.key[...],config))[0]
    def build_pullback(params,rest,p,mask,y,coarse):return jax.vjp(lambda par:pure_loss(par,rest,p,mask,y,coarse),params)
    start=time.perf_counter();build=jax.jit(build_pullback).lower(params,rest,*payload).compile();compile_times['forward_and_VJP_residuals']=time.perf_counter()-start
    value,pullback=build(params,rest,*payload);jax.block_until_ready((value,pullback))
    start=time.perf_counter();backward=jax.jit(lambda pull,tangent:pull(tangent)).lower(pullback,jnp.ones_like(value)).compile();compile_times['backward']=time.perf_counter()-start
    timings['backward'],(grad,)=timed(lambda:backward(pullback,jnp.ones_like(value)),repetitions=repetitions);cost['backward']=backward.cost_analysis()
    # Cross-check the isolated pullback against the same full model's nnx gradient.
    cj=json.dumps(config,sort_keys=True);(reference_value,_),reference_grad=loss_gradient(model,*payload,cj);jax.block_until_ready(reference_grad)
    ga=np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(grad)]);gb=np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(reference_grad)])
    relative=float(np.linalg.norm(ga.astype(float)-gb.astype(float))/max(np.linalg.norm(gb.astype(float)),1e-30))
    modules={}
    for name in grad:
        a=np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(grad[name])]).astype(float)
        b=np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(reference_grad[name])]).astype(float)
        modules[name]=dict(max_absolute=float(np.max(np.abs(a-b))),relative_L2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),reference_norm=float(np.linalg.norm(b)))
    write(out/'isolated_gradient_comparison.json',dict(loss=float(value),reference_loss=float(reference_value),relative_L2=relative,max_absolute=float(np.max(np.abs(ga-gb))),
        allclose_atol_1e_6_rtol_1e_4=bool(np.allclose(ga,gb,atol=1e-6,rtol=1e-4)),modules=modules,timings=timings,compile_seconds=compile_times))
    assert np.isclose(float(value),float(reference_value),rtol=1e-5,atol=1e-6)
    decomposition_pass=relative<1e-4
    fused_reference_relative=None
    if not decomposition_pass:
        assert model.kind=='rfnet','Unexpected decomposition gradient discrepancy'
        # Test identical fused has-aux mathematics independently of NNX's transform.
        # Do not relax the failed split-forward/backward comparison or use that
        # gradient for optimizer timing. Its timing remains explicitly approximate.
        def pure_aux(params,rest,p,mask,y,coarse):
            m=nnx.merge(graph,params,rest)
            return m.loss(p,mask,y,m.key[...],config,coarse)
        (fused_value,_),fused_grad=jax.jit(jax.value_and_grad(pure_aux,has_aux=True))(params,rest,*payload)
        jax.block_until_ready(fused_grad)
        fg=np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(fused_grad)]).astype(float)
        fused_reference_relative=float(np.linalg.norm(fg-gb.astype(float))/max(np.linalg.norm(gb.astype(float)),1e-30))
        write(out/'fused_gradient_control.json',dict(loss=float(fused_value),reference_loss=float(reference_value),relative_L2=fused_reference_relative,
            max_absolute=float(np.max(np.abs(fg-gb.astype(float)))),split_VJP_strict_gate_passed=False))
        assert fused_reference_relative<1e-4 and np.isclose(float(fused_value),float(reference_value),rtol=1e-5,atol=1e-6)
        grad=reference_grad
    start=time.perf_counter();optim=optimizer_only.lower(model,opt,grad).compile();compile_times['optimizer_only']=time.perf_counter()-start
    values=[]
    for i in range(repetitions+2):
        reset(model,mp);reset(opt,op);start=time.perf_counter();result=optim(model,opt,grad);sync(model,opt,result)
        if i>=2:values.append(time.perf_counter()-start)
    reset(model,mp);reset(opt,op)
    timings['optimizer_only']=dict(seconds=values,mean=float(np.mean(values)))
    loading=[];transfers=[]
    for i in range(50):
        start=time.perf_counter();host=data.batch(i*config['batch_size'],config['batch_size'],model.kind);loading.append(time.perf_counter()-start)
        start=time.perf_counter();device=tuple(jax.device_put(x) if x is not None else None for x in host);jax.block_until_ready(device);transfers.append(time.perf_counter()-start)
    timings['data_loading']=dict(seconds=loading,mean=float(np.mean(loading)));timings['H2D']=dict(seconds=transfers,mean=float(np.mean(transfers)))
    if model.kind=='fm':
        keys=jnp.stack([key_for(2026,f'cache-probe-{i}') for i in range(config['batch_size'])])
        start=time.perf_counter();infer=sample.lower(model,payload[0],payload[1],keys).compile();compile_times['Euler50_B32']=time.perf_counter()-start
        timings['Euler50_B32'],cloud=timed(lambda:infer(model,payload[0],payload[1],keys),repetitions=50)
        assert cloud.shape==(32,2048,3);cost['Euler50_B32']=infer.compiled.cost_analysis()
    if model.kind=='rfnet':
        geom=jax.jit(lambda c,p,m:(pyramid(c,jnp.ones(c.shape[:2],bool)),pyramid(p,m)))
        timings['FPS_pyramids_only'],_=timed(lambda:geom(payload[3],payload[0],payload[1]),repetitions=repetitions)
    assert before==state_hash(model) and opt_before==state_hash(opt)
    write(out/'components.json',dict(status='PASS' if decomposition_pass else 'COMPLETE_WITH_SPLIT_VJP_LIMITATION',model=model.kind,checkpoint=receipt['path'],batch=config['batch_size'],timings=timings,compile_seconds=compile_times,
        compiler_cost_analysis=serial(cost),isolated_backward_relative_L2_vs_nnx=relative,JAX_memory=jax.devices()[0].memory_stats(),
        split_VJP_strict_gate_passed=decomposition_pass,fused_pure_gradient_relative_L2_vs_nnx=fused_reference_relative,
        isolated_backward_timing_approximate=not decomposition_pass,optimizer_timing_uses_production_reference_gradient=not decomposition_pass,
        component_repetitions=repetitions,counts=dict(data_loading=50,cache_inference=50 if model.kind=='fm' else 0),
        boundaries='Frozen synchronized component timings, resident activations for backward. Fused full-step timing is measured separately; components need not add. Optimizer probes reset state and never save it.',
        saved_model_and_optimizer_unchanged=True))
    print('COMPONENT PROFILE PASS',model.kind,{k:v['mean'] for k,v in timings.items()},flush=True)
