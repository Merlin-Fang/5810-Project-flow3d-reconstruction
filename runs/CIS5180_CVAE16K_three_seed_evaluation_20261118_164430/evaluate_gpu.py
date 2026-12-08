"""Bounded selected-checkpoint inference and latent diagnostics, physicalGPU2 only."""
import os,sys,time,json,traceback,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));OUT=Path(__file__).resolve().parent
RUN=ROOT/'runs/CIS5180_final_20261118_020617_812125'
from experiments.cis5180_16k.runtime import gpu_entry,verify_gpu,PeakMemory
entry=gpu_entry();assert entry['GPU']==2
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR','/tmp/cis5180_16k_compilation_cache');os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS','1')
import numpy as np,jax
from flax import nnx
from experiments.cis5180_16k.inference import load_run,key_for,posterior_diagnostic
from experiments.cis5180_16k.engine import state_hash
from experiments.cis5180_16k.models import sample,inventory
from experiments.cis5180_16k.data import read,write

@nnx.jit
def mean_sample(model,p,mask):
    c=model.condition(p,mask);mu,_=model.prior(c);return model.decode(c,mu)[1]

cohort=['f8396813f9b4a1db40171a0815622f3f','f7a152f5bd03cf8dafe1d4530f4c6e24','ed81be0e17b21870190e80dd9479ffb6','da1219003ad3d14abecf71e2e014ff6f','8590a6c8270375e34b5a812ecf553410','dfce5b313bebfba3ef8e28849949a11a','a77879318434261612725caceb9cca76','ad6cc6e829ff73c3f9d5944305b0eb4']
placement=verify_gpu(2);restores=[]
try:
 with PeakMemory(2) as memory:
  for seed in range(3):
    run=RUN/f'CIS5180_cvae_seed{seed}';best=read(run/'best.json');cp=best['checkpoint']['path'];out=OUT/f'seed{seed}';out.mkdir(exist_ok=False)
    model,opt,config,data,receipt=load_run(run,cp);before=state_hash(model);obefore=state_hash(opt)
    assert receipt['updates']==best['checkpoint']['updates'] and len(data.dataset.val_ids)==100
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(nnx.state(model)))
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(nnx.state(opt)))
    restores.append(dict(seed=seed,kind='selected',updates=receipt['updates'],model_optimizer_RNG_cursor_hashes_validated=True))
    predictions=[];post=[];kl=[];qmean=[];pmean=[];qstd=[];pstd=[];times=[];ids=list(data.dataset.val_ids)
    for i in range(100):
      p,mask,gt,obj=data.validation(i);p,mask=map(jax.device_put,(p,mask));key=key_for(2026,obj)[None]
      if i==0:
        st=time.perf_counter();warm=sample(model,p,mask,key);jax.block_until_ready(warm);warm_seconds=time.perf_counter()-st
      st=time.perf_counter();prediction=np.asarray(sample(model,p,mask,key))[0];times.append(time.perf_counter()-st)
      assert prediction.shape==(16384,3) and np.isfinite(prediction).all();predictions.append(prediction)
      po,kld,qm,pm,qs,ps=posterior_diagnostic(model,p,mask,jax.device_put(gt),key)
      post.append(np.asarray(po)[0]);kl.append(np.asarray(kld)[0]);qmean.append(np.asarray(qm)[0]);pmean.append(np.asarray(pm)[0]);qstd.append(np.asarray(qs)[0]);pstd.append(np.asarray(ps)[0])
      if i%20==0:print('SELECTED INFERENCE',seed,receipt['updates'],i+1,100,flush=True)
    predictions=np.asarray(predictions);prior_saved=np.load(run/'validation'/f'update_{receipt["updates"]:08d}_seed_2026/predictions.npy')
    assert np.array_equal(predictions,prior_saved),'Selected prior inference differs from the immutable recorded validation'
    np.save(out/'prior_predictions.npy',predictions);np.save(out/'posterior_diagnostic_predictions.npy',np.asarray(post))
    np.savez(out/'latent_parameters.npz',KL=np.asarray(kl),posterior_mean=np.asarray(qmean),prior_mean=np.asarray(pmean),posterior_std=np.asarray(qstd),prior_std=np.asarray(pstd))
    sampled=[];mean_clouds=[];cohort_ids=['02958343/'+x for x in cohort]
    for obj in cohort_ids:
      i=ids.index(obj);p,mask,gt,_=data.validation(i);p,mask=map(jax.device_put,(p,mask));clouds=[]
      for draw in range(8):clouds.append(np.asarray(sample(model,p,mask,key_for(2026+draw,obj)[None]))[0])
      assert np.array_equal(clouds[0],predictions[i]);sampled.append(clouds);mean_clouds.append(np.asarray(mean_sample(model,p,mask))[0])
      print('LATENT DRAWS',seed,obj,8,flush=True)
    np.save(out/'eight_prior_samples.npy',np.asarray(sampled));np.save(out/'prior_mean_predictions.npy',np.asarray(mean_clouds))
    assert before==state_hash(model) and obefore==state_hash(opt)
    write(out/'inference.json',dict(seed=seed,checkpoint=cp,checkpoint_updates=receipt['updates'],receipt=receipt,ids=ids,view=0,base_noise_seed=2026,
      noise_policy='key_for(base_seed,object_id,view0)[None], SHA256+fold_in; one prior sample/car; no best-of-K',
      per_car_latency_seconds=times,first_compile_and_warm_seconds=warm_seconds,parameters=inventory(model),
      identical_to_recorded_validation_bitwise=True,model_optimizer_unchanged=True,latent_cohort_ids=cohort_ids,draw_base_seeds=list(range(2026,2034)),
      restored_full_optimizer_RNG_and_cursor=True,GT_used_only_for_posterior_diagnostics_and_scoring=True))
    del model,opt;gc.collect()
  # Seed0's selected50K and final60K differ. Validate the complete final state too;
  # its already-saved100-car endpoint predictions will be independently rescored.
  model,opt,config,data,receipt=load_run(RUN/'CIS5180_cvae_seed0');assert receipt['updates']==60000
  restores.append(dict(seed=0,kind='final',updates=60000,model_optimizer_RNG_cursor_hashes_validated=True))
  assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(nnx.state(opt)))
 write(OUT/'GPU_evaluation_complete.json',dict(status='PASS',entry=entry,placement=placement,restores=restores,peak_process_GPU_bytes=memory.peak,
   no_optimizer_updates=True,no_training_source_modifications=True,primary_samples=300,additional_latent_samples=192))
 print('BOUNDED GPU EVALUATION COMPLETE',flush=True)
except BaseException as e:
 traceback.print_exc();write(OUT/f'GPU_failure_{os.getpid()}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
