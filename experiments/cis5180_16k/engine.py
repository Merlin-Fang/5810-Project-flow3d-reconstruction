"""Reproducible bounded training/checkpoints, shared by future independent seeds."""
from functools import partial
from pathlib import Path
import hashlib,json,os,time
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
import optax
from .data import ROOT,Data,read,write,digest
from .models import PCNCVAE,FM2048,inventory
from .rfnet import RFNet16K


def serial(value):return json.loads(json.dumps(value,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),allow_nan=False))


def source_hashes():
    core=['__init__.py','chamfer.py','data.py','driver.py','engine.py','geometry.py','inference.py','models.py','rfnet.py','runtime.py']
    paths=[ROOT/'experiments/cis5180_16k'/name for name in core]
    paths+=[ROOT/p for p in ['models/ca_enc_fm.py','models/coarse_conditioning_fm.py','models/transenc_fm.py','models/utils.py','data_processing/dataset.py','data_processing/splits.py']]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def model_factory(kind,seed,config=None):
    config=config or {}
    if kind=='cvae':return PCNCVAE(seed=seed,latent=config.get('latent',64))
    if kind=='fm':
        assert config.get('output_points',2048)==2048 and config.get('euler_steps',50)==50
        assert config.get('encoder_LR_ratio',1.)==1.,'Scratch-encoder protocol uses the same LR as the field'
        return FM2048(seed=seed)
    if kind=='rfnet':
        assert config.get('upsample_factor',8)==8 and config.get('output_points',16384)==16384
        return RFNet16K(seed=seed,scale=config.get('output_scale',.001))
    raise ValueError(kind)


def state_hash(module,params_only=False):
    state=nnx.state(module,nnx.Param) if params_only else nnx.state(module);h=hashlib.sha256()
    for path,value in jax.tree_util.tree_flatten_with_path(state)[0]:
        if jax.dtypes.issubdtype(value.dtype,jax.dtypes.prng_key):value=jax.random.key_data(value)
        a=np.asarray(value);h.update(str(path).encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def optimizer(model,config):
    schedule=optax.warmup_cosine_decay_schedule(init_value=0.,peak_value=config['learning_rate'],warmup_steps=config['warmup'],
        decay_steps=config['horizon'],end_value=config['end_learning_rate'])
    if model.kind=='fm':
        def labels(params):
            def label(path,value):
                p='/'.join(str(getattr(k,'key',getattr(k,'idx',k))) for k in path)
                return 'dormant' if 'spatial' in p or p.startswith('decoder/memory/') else 'active'
            return jax.tree_util.tree_map_with_path(label,params)
        tx=optax.chain(optax.clip_by_global_norm(1.),optax.multi_transform({'active':optax.adam(schedule),'dormant':optax.set_to_zero()},labels))
    else:tx=optax.chain(optax.clip_by_global_norm(1.),optax.adam(schedule))
    return nnx.Optimizer(model,tx,wrt=nnx.Param),schedule


def sync(model,opt,result):jax.block_until_ready((nnx.state(model),nnx.state(opt),result))


@partial(nnx.jit,static_argnames=('config_json',))
def train_step(model,opt,p,mask,target,coarse,*,config_json):
    config=json.loads(config_json)
    def objective(m):
        if m.kind=='rfnet':return m.loss(p,mask,target,m.key[...],config,coarse)
        return m.loss(p,mask,target,m.key[...],config)
    (value,metrics),grad=nnx.value_and_grad(objective,has_aux=True)(model)
    norm=optax.tree.norm(grad);finite=jnp.isfinite(value)&jnp.isfinite(norm)
    roots={k:optax.tree.norm(v) for k,v in grad.items()}
    def advance(m,o,g):
        o.update(m,g);m.key[...]=jax.random.split(m.key[...])[1];m.updates[...]+=1;m.presentations[...]+=len(p)
    nnx.cond(finite,advance,lambda m,o,g:None,model,opt,grad)
    return dict(metrics,loss=value,gradient_norm=norm,gradient_by_module=roots,finite=finite)


def device_batch(data,model,config):
    st=time.perf_counter();host=data.batch(int(model.presentations[...]),config['batch_size'],model.kind);loading=time.perf_counter()-st
    st=time.perf_counter();device=tuple(jax.device_put(x) if x is not None else None for x in host);jax.block_until_ready(device)
    return device,dict(data_loading_seconds=loading,H2D_seconds=time.perf_counter()-st)


def payload_hash(payload):
    h=hashlib.sha256()
    for x in payload:
        if x is not None:h.update(np.asarray(x).tobytes())
    return h.hexdigest()


def checkpoint(model,opt,run,data,config,reference=False):
    import orbax.checkpoint as ocp
    run=Path(run).resolve();assert run.is_relative_to(ROOT/'runs') and run.name.startswith('CIS5180')
    update=int(model.updates[...]);assert update==int(opt.step[...])
    path=run/('resume_reference' if reference else 'checkpoints')/f'update_{update:08d}'
    path.mkdir(parents=True,exist_ok=False);start=time.perf_counter();cp=ocp.PyTreeCheckpointer()
    try:cp.save(path/'state',dict(model=nnx.state(model),optimizer=nnx.state(opt)))
    finally:cp.close()
    receipt=dict(path=str(path),updates=update,presentations=int(model.presentations[...]),model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),
        config_sha256=digest(run/'config.json'),cursor=data.cursor(int(model.presentations[...]),config['batch_size']),training_key=np.asarray(model.key[...]),
        save_seconds=time.perf_counter()-start)
    write(path/'receipt.json',receipt)
    if not reference:
        temp=run/f'latest.json.tmp.{os.getpid()}';write(temp,receipt);os.replace(temp,run/'latest.json')
    return receipt


def restore(model,opt,run,path,data,config):
    import orbax.checkpoint as ocp
    run=Path(run).resolve();path=Path(path).resolve();receipt=read(path/'receipt.json')
    assert digest(run/'config.json')==receipt['config_sha256'],'checkpoint/config mismatch'
    assert source_hashes()==config['source_hashes'],'source/config mismatch'
    target=dict(model=nnx.state(model),optimizer=nnx.state(opt));cp=ocp.PyTreeCheckpointer()
    try:state=cp.restore(path/'state',args=ocp.args.PyTreeRestore(item=target,partial_restore=False,restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
    finally:cp.close()
    nnx.update(model,state['model']);nnx.update(opt,state['optimizer'])
    assert state_hash(model)==receipt['model_sha256'] and state_hash(opt)==receipt['optimizer_sha256']
    assert data.cursor(int(model.presentations[...]),config['batch_size'])==receipt['cursor']
    assert int(model.updates[...])==int(opt.step[...])==receipt['updates']
    np.testing.assert_array_equal(np.asarray(model.key[...]),receipt['training_key'])
    return receipt


def resolved_config(base,kind,seed,purpose,cache=None):
    config={k:base[k] for k in ['schema','dataset_path','target_cache','input_points','chamfer','reproducibility','xla_flags']}
    config.update(base[kind]);config.update(model=kind,seed=seed,purpose=purpose,source_hashes=source_hashes(),coarse_cache=str(Path(cache).resolve()) if cache else None)
    return config


def train(run,base,kind,seed,stop,resume=False,record_next=False,cache=None,purpose='pilot'):
    run=Path(run).resolve()
    if purpose=='pilot' and stop>{'cvae':300,'fm':300,'rfnet':150}[kind]:raise ValueError('Pilot budget exceeded')
    if resume:
        config=read(run/'config.json');assert config['seed']==seed and config['model']==kind and config['purpose']==purpose
        assert source_hashes()==config['source_hashes']
        assert os.environ.get('XLA_FLAGS','')==config['xla_flags'],'Declare the checkpoint reproducibility flags'
    else:
        run.mkdir(parents=True,exist_ok=False);config=resolved_config(base,kind,seed,purpose,cache)
        assert os.environ.get('XLA_FLAGS','')==config['xla_flags'],'Use declared and audited XLA flags'
        write(run/'config.json',config)
    assert stop<=config['horizon']
    data=Data(config,verify=True)
    if kind=='fm':data.attach_targets()
    if kind=='rfnet':data.attach_cache(config['coarse_cache'],purpose)
    model=model_factory(kind,seed,config);opt,schedule=optimizer(model,config)
    initial=dict(model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),parameters=inventory(model),pretrained=False,seed=seed)
    if resume:restored=restore(model,opt,run,read(run/'latest.json')['path'],data,config)
    else:
        write(run/'initialization.json',initial);checkpoint(model,opt,run,data,config)
    first=int(model.updates[...]);assert first<stop
    payload,_=device_batch(data,model,config);config_json=json.dumps(config,sort_keys=True)
    st=time.perf_counter();compiled=train_step.lower(model,opt,*payload,config_json=config_json).compile();compile_seconds=time.perf_counter()-st
    analysis=compiled.compiled.memory_analysis();memory_estimate=analysis._asdict() if hasattr(analysis,'_asdict') else str(analysis)
    required=analysis.temp_size_in_bytes+analysis.argument_size_in_bytes+analysis.output_size_in_bytes-analysis.alias_size_in_bytes
    if required>40*2**30:raise RuntimeError(f'Compiled peak estimate {required/2**30:.2f}GiB exceeds the40GiB pilot guard; diagnose before running')
    expected_path=run/f'expected_next_after_{first:08d}.json';expected=read(expected_path) if resume and expected_path.is_file() else None
    history=run/'metrics.jsonl'
    if resume:
        previous=[json.loads(x) for x in history.read_text().splitlines()];assert previous[-1]['step']==first
    invocation=[];wall=time.perf_counter();resume_result=None;steady_start=None;excluded_steady_seconds=0.;monitoring=[]
    with history.open('a' if resume else 'x',buffering=1) as log:
        for step in range(first,stop):
            st=time.perf_counter();payload,loading=device_batch(data,model,config)
            signature=payload_hash(payload) if step==first and expected else None
            update=time.perf_counter();metrics=compiled(model,opt,*payload);sync(model,opt,metrics);update_seconds=time.perf_counter()-update
            assert bool(metrics['finite']) and int(model.updates[...])==int(opt.step[...])==step+1
            if step==first and expected:
                actual=dict(payload_sha256=signature,model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),metrics=serial(metrics),cursor=data.cursor(int(model.presentations[...]),config['batch_size']))
                assert actual=={k:expected[k] for k in actual},'Fresh-process exact continuation failed; no tolerance silently substituted'
                resume_result=dict(status='PASS',exact_model_optimizer_RNG_cursor=True,exact_metrics=True,exact_inputs=True,restored_update=first)
                write(run/f'resume_verified_at_{first:08d}.json',resume_result)
            row=dict(step=step+1,pairs=int(model.presentations[...]),update_seconds=update_seconds,
                learning_rate=float(schedule(step)),**loading,**serial(metrics))
            row['end_to_end_seconds']=time.perf_counter()-st;log.write(json.dumps(row)+'\n');invocation.append(row)
            if (step+1)%10==0:print('TRAIN',kind,'step',step+1,'loss',row['loss'],'s/update',row['end_to_end_seconds'],flush=True)
            monitor_due=purpose=='full' and (step+1)%config['monitor_every']==0 and step+1<stop
            if ((step+1)%1000==0 or monitor_due) and step+1<stop:
                saved=time.perf_counter();checkpoint(model,opt,run,data,config)
                if monitor_due:
                    from .inference import evaluate
                    report=evaluate(run,run/'monitoring'/f'update_{step+1:08d}',8,2026);monitoring.append(report)
                if steady_start is not None:excluded_steady_seconds+=time.perf_counter()-saved
            if len(invocation)==10:steady_start=time.perf_counter()
    steady_wall=time.perf_counter()-steady_start-excluded_steady_seconds
    save_receipt=checkpoint(model,opt,run,data,config);wall=time.perf_counter()-wall
    if record_next:
        payload,_=device_batch(data,model,config);signature=payload_hash(payload);metrics=compiled(model,opt,*payload);sync(model,opt,metrics)
        reference=checkpoint(model,opt,run,data,config,reference=True)
        write(run/f'expected_next_after_{stop:08d}.json',dict(payload_sha256=signature,model_sha256=state_hash(model),optimizer_sha256=state_hash(opt),
            metrics=serial(metrics),cursor=data.cursor(int(model.presentations[...]),config['batch_size']),reference_checkpoint=reference['path']))
    steady=invocation[10:]
    receipt=dict(status='COMPLETE_BOUNDED_INVOCATION',model=kind,start_update=first,completed_update=stop,compile_seconds=compile_seconds,
        invocation_wall_seconds=wall,checkpoint_save_seconds=save_receipt['save_seconds'],measured_updates=len(steady),
        mean_end_to_end_seconds=steady_wall/len(steady),steady_wall_seconds=steady_wall,median_end_to_end_seconds=float(np.median([x['end_to_end_seconds'] for x in steady])),
        mean_model_update_seconds=float(np.mean([x['update_seconds'] for x in steady])),mean_data_loading_seconds=float(np.mean([x['data_loading_seconds'] for x in steady])),
        mean_H2D_seconds=float(np.mean([x['H2D_seconds'] for x in steady])),compiled_memory=memory_estimate,resume=resume_result,
        JAX_memory=jax.devices()[0].memory_stats(),compiled_estimated_peak_bytes=required,discarded_next_step_reference=record_next,checkpoint=save_receipt['path'],periodic_monitoring=monitoring)
    write(run/f'invocation_{first:08d}_{stop:08d}.json',receipt)
    return receipt
