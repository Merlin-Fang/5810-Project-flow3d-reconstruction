"""Exactly one fixed-seed inference call per documented model, no GT access."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from team_completion.artifacts import export_ply


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_hash(model):
    import jax
    from flax import nnx
    h=hashlib.sha256()
    for path,value in jax.tree_util.tree_flatten_with_path(nnx.state(model))[0]:
        if jax.dtypes.issubdtype(value.dtype,jax.dtypes.prng_key):value=jax.random.key_data(value)
        a=np.asarray(value);h.update(str(path).encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['kde','cvae','fm_rfnet'],required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    run=a.run.resolve();cfg=json.loads((run/'config.json').read_text());name=a.model
    paths=[run/(name+'_output.npy'),run/(name+'_output.ply'),run/(name+'_receipt.json')]
    if any(p.exists() for p in paths):raise FileExistsError('Model output already exists')
    receipt=dict(model=name,entrypoint=cfg['models'][name]['entrypoint'],status='failed',forward_calls=0,seed=cfg['seed'],
                 batch_size=1,key_policy=cfg['key_policy'],preprocessing_changed=False,
                 input_sha256=cfg['input_sha256'],evaluation=cfg['evaluation'],
                 source_script_sha256=digest(__file__),forbidden_data_accesses=[])
    forbidden=[(ROOT/'data').resolve(),(ROOT/'runs/CIS5180_16K_readiness_20261117/data_fps2048').resolve()]
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if any(path.is_relative_to(base) for base in forbidden):
                receipt['forbidden_data_accesses'].append(str(path));raise PermissionError('Qualitative inference must not read dataset/GT arrays: '+str(path))
    sys.addaudithook(guard)
    with np.load(run/'input_arrays.npz',allow_pickle=False) as f:partial=f['partial'];mask=f['mask']
    assert partial.shape==(1,2048,3) and partial.dtype==np.float32 and mask.shape==(1,2048) and mask.dtype==bool
    assert np.isfinite(partial[mask]).all() and mask.any()
    receipt['valid_input_points']=int(mask.sum())
    try:
        if name=='kde':
            from baselines.kde import ObservationGaussianKDE
            from team_completion.adapters import ObservationCompletionAdapter
            kde=ObservationGaussianKDE();predictor=ObservationCompletionAdapter(kde)
            start=time.perf_counter();receipt['forward_calls']+=1
            xyz=predictor.complete(partial[0],mask[0],seed=cfg['seed'])
            receipt.update(inference_seconds=time.perf_counter()-start,model_load_seconds=0.,backend='NumPy/SciPy CPU',
                           kde_metadata=kde.last_metadata,mask_handling='Existing adapter passes only mask-True observations; no normalization/filtering')
        else:
            if os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')!='false':raise RuntimeError('JAX preallocation must be disabled')
            if float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION','1'))>.06:raise RuntimeError('Use the declared conservative JAX fraction')
            expected_gpu=cfg.get('gpu_uuid','GPU-629bacc6-5fca-fb0f-4ec0-dbfe023e7e33')
            if expected_gpu not in ('GPU-4b82d0eb-ed79-82e2-b3a4-915e91861205','GPU-9b21a208-b26f-9d44-3ecb-c7fb6002f5cf','GPU-629bacc6-5fca-fb0f-4ec0-dbfe023e7e33'):raise RuntimeError('Only explicitly authorized GPUs 1,2,3 are supported')
            if os.environ.get('CUDA_VISIBLE_DEVICES')!=expected_gpu:raise RuntimeError('Expected assigned GPU UUID only')
            import jax
            if jax.default_backend()!='gpu' or len(jax.devices())!=1:raise RuntimeError('Single CUDA GPU required; no CPU fallback')
            receipt['jax_environment']={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','JAX_PLATFORMS','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','XLA_FLAGS','JAX_COMPILATION_CACHE_DIR']}
            receipt['jax_version']=jax.__version__;receipt['devices']=[str(d) for d in jax.devices()]
            start=time.perf_counter()
            if name=='cvae':
                from team_completion import load_cvae_predictor
                predictor=load_cvae_predictor(checkpoint_path=cfg['models'][name]['checkpoint'])
                modules=[predictor._model];receipt['checkpoint']=predictor.metadata
            else:
                from experiments.cis5180_16k.api import load_completion
                predictor=load_completion(cfg['models'][name]['run'])
                assert predictor.refiner is not None
                assert predictor.metadata['checkpoint']['model_sha256']==cfg['models'][name]['checkpoints']['Stage2']['model_sha256']
                assert predictor.metadata['stage1_checkpoint']['model_sha256']==cfg['models'][name]['checkpoints']['Stage1']['model_sha256']
                modules=[predictor.generator,predictor.refiner];receipt['checkpoint']=predictor.metadata
                receipt['fm_sampling']='One full FM Euler50 inference followed once by paired RFNet x8; no separate coarse replay'
            receipt['model_load_seconds']=time.perf_counter()-start
            before=[state_hash(m) for m in modules]
            pdev,mdev=map(jax.device_put,(partial,mask));key=jax.random.PRNGKey(cfg['seed'])[None]
            jax.block_until_ready((pdev,mdev,key))
            start=time.perf_counter();receipt['forward_calls']+=1
            # No warm-up, repeated samples, best-of-K, or extra timing invocation.
            output=predictor(pdev,mdev,key);jax.block_until_ready(output);xyz=np.asarray(output)[0]
            receipt['inference_seconds']=time.perf_counter()-start
            after=[state_hash(m) for m in modules];assert before==after,'Inference mutated model state'
            receipt.update(model_state_hashes_before=before,model_state_hashes_after=after,model_states_unchanged=True,
                           backend='JAX CUDA float32; no AMP',mask_handling='Original float32 B1 partial and boolean mask passed unchanged')
            receipt['jax_device_memory_stats']=jax.devices()[0].memory_stats()
        assert xyz.shape==(16384,3) and xyz.dtype==np.float32 and np.isfinite(xyz).all()
        assert receipt['forward_calls']==1 and digest(cfg['input'])==cfg['input_sha256']
        with paths[0].open('xb') as f:np.save(f,xyz,allow_pickle=False)
        export_ply(paths[1],xyz)
        receipt.update(status='completed',output_points=len(xyz),output_dtype=str(xyz.dtype),output_sha256=digest(paths[0]),
                       output_min_xyz=xyz.min(0).tolist(),output_max_xyz=xyz.max(0).tolist(),
                       timing_note='One cold inference call; compilation and output transfer included, no steady-state latency benchmark')
        print(json.dumps({k:receipt[k] for k in ['model','status','forward_calls','inference_seconds','output_points']}),flush=True)
    except BaseException as exc:
        receipt['error']=repr(exc);raise
    finally:
        with paths[2].open('x') as f:json.dump(receipt,f,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v));f.write('\n')


if __name__=='__main__':main()
