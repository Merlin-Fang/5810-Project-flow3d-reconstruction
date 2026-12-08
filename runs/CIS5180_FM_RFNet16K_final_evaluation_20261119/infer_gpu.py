"""Fresh-process GT-free actual B1 pipeline; independent B32-cache replay and latency."""
import os,sys,time,hashlib,json,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import ROOT,OUT,RUN,OLD,read,write,digest,csv_write
lock=open('/tmp/cis5180_final_rfnet_eval_gpu3.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
from experiments.cis5180_16k.runtime import gpu_entry,verify_gpu,PeakMemory
entry=gpu_entry();assert entry['GPU']==3;placement=verify_gpu(3)
# No prepared dataset, GT, train cache or FPS target is needed in this process.
blocked=[]
forbidden=[(ROOT/'data').resolve(),(ROOT/'runs/CIS5180_16K_readiness_20261117/data_fps2048').resolve()]
def guard(event,args):
 if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(args[0])).resolve()
  if any(p.is_relative_to(base) for base in forbidden):
   blocked.append(str(p));raise AssertionError('Inference attempted dataset/GT access: '+str(p))
sys.addaudithook(guard)
import numpy as np,jax,jax.numpy as jnp
from flax import nnx
from experiments.cis5180_16k.api import load_completion
from experiments.cis5180_16k.models import sample,inventory
from experiments.cis5180_16k.rfnet import sample_rf
from experiments.cis5180_16k.inference import key_for
from experiments.cis5180_16k.engine import state_hash
with np.load(OUT/'inference_inputs_no_GT.npz',allow_pickle=False) as f:
 assert set(f.files)=={'partial','mask','object_ids'}
 partial=f['partial'];mask=f['mask'];ids=f['object_ids'].tolist()
assert partial.shape==(100,2048,3) and partial.dtype==np.float32 and mask.dtype==bool
run=RUN/'CIS5180_rfnet_seed0';best=read(run/'best.json')['checkpoint'];final=read(run/'final.json')
assert best['path']==final['path'],'This API loads latest; explicit selected restore is required if they differ.'
with PeakMemory(3) as memory:
 api=load_completion(run);fm=api.generator;rf=api.refiner
 assert api.metadata['checkpoint']['model_sha256']==best['model_sha256']
 manifest=read(RUN/'validation_coarse_seed0/manifest.json');train=read(RUN/'coarse_seed0/manifest.json')
 assert state_hash(fm)==manifest['stage1_model_sha256']==train['stage1_model_sha256']
 assert api.metadata['stage1_checkpoint']['updates']==50000 and manifest['sampling']=='Euler50' and not manifest['oracle_GT_used_by_generator']
 before=[state_hash(fm),state_hash(rf)]
 cache=np.load(RUN/'validation_coarse_seed0/coarse.npy',mmap_mode='r')
 scheduled=np.load(run/'validation/update_00120000_seed_2026/predictions.npy',mmap_mode='r')
 regenerated=[];batch_replay=[]
 for start in range(0,100,32):
  indices=list(range(start,min(start+32,100)));count=len(indices);indices+=indices[-1:]*(32-count)
  p,m=map(jax.device_put,(partial[indices],mask[indices]));keys=jnp.stack([key_for(2026,ids[i])[...] for i in indices])
  cloud=np.asarray(sample(fm,p,m,keys))[:count];regenerated.extend(cloud)
  batch_replay.append(dict(start=start,count=count,bitwise_equal=bool(np.array_equal(cloud,cache[start:start+count])),
   max_abs_difference=float(np.abs(cloud-cache[start:start+count]).max())))
  print('INDEPENDENT_B32_CACHE_REPLAY',batch_replay[-1],flush=True)
 regenerated=np.array(regenerated);np.save(OUT/'coarse_B32_independent.npy',regenerated)
 forward_rf=nnx.jit(lambda model,p,m,c:model.forward(c,p,m))
 coarse=[];dense=[];timings=[];displacements=[];comparisons=[];warm_seconds=None
 for i,obj in enumerate(ids):
  p,m=map(jax.device_put,(partial[i:i+1],mask[i:i+1]));key=key_for(2026,obj)[None]
  if i==0:
   start=time.perf_counter();warm=api(p,m,key);jax.block_until_ready(warm);warm_seconds=time.perf_counter()-start
  t=time.perf_counter();c=sample(fm,p,m,key);jax.block_until_ready(c);fm_seconds=time.perf_counter()-t
  t=time.perf_counter();ref=sample_rf(rf,p,m,key,c);jax.block_until_ready(ref);rf_seconds=time.perf_counter()-t
  t=time.perf_counter();prediction=np.asarray(api(p,m,key))[0];combined=time.perf_counter()-t
  c_host=np.asarray(c)[0];assert np.array_equal(prediction,np.asarray(ref)[0])
  assert prediction.shape==(16384,3) and prediction.dtype==np.float32 and np.isfinite(prediction).all()
  if i==0:
   assert np.array_equal(prediction,np.asarray(api(p,m,key))[0]),'Same-key replay differs'
   modified=partial[:1].copy();modified[~mask[:1]]=10000.
   assert np.array_equal(prediction,np.asarray(api(jax.device_put(modified),m,key))[0]),'Masked padding affected output'
  cached_prediction=np.asarray(sample_rf(rf,p,m,key,jax.device_put(cache[i:i+1])))[0]
  center,fine,disp=forward_rf(rf,p,m,c);center,fine=map(np.asarray,(center,fine))
  np.testing.assert_allclose(fine[0],prediction,rtol=2e-5,atol=2e-6)
  cmove=np.linalg.norm(center[0]-c_host,axis=-1)
  child=np.linalg.norm(prediction.reshape(2048,8,3)-center[0,:,None],axis=-1)
  total=np.linalg.norm(prediction.reshape(2048,8,3)-c_host[:,None],axis=-1)
  displacements.append(dict(object_id=obj,center_mean=float(cmove.mean()),center_p95=float(np.percentile(cmove,95)),center_max=float(cmove.max()),
   child_mean=float(child.mean()),child_p95=float(np.percentile(child,95)),child_max=float(child.max()),
   original_parent_mean=float(total.mean()),original_parent_p95=float(np.percentile(total,95)),original_parent_max=float(total.max()),
   fraction_parent_moves_over_01=float((total>.1).mean())))
  comparisons.append(dict(object_id=obj,B1_coarse_matches_cache_bitwise=bool(np.array_equal(c_host,cache[i])),
   B1_coarse_vs_cache_max_abs=float(np.abs(c_host-cache[i]).max()),cached_RF_matches_scheduled_bitwise=bool(np.array_equal(cached_prediction,scheduled[i])),
   actual_B1_pipeline_matches_scheduled_bitwise=bool(np.array_equal(prediction,scheduled[i])),
   actual_B1_vs_scheduled_max_abs=float(np.abs(prediction-scheduled[i]).max())))
  coarse.append(c_host);dense.append(prediction);timings.append(dict(object_id=obj,FM_Euler50_seconds=fm_seconds,RFNet_seconds=rf_seconds,
   component_sum_seconds=fm_seconds+rf_seconds,full_API_including_output_transfer_seconds=combined))
  if i%10==0:print('ACTUAL_PIPELINE_B1',i+1,100,flush=True)
 assert before==[state_hash(fm),state_hash(rf)]
 np.save(OUT/'coarse_B1.npy',np.array(coarse));np.save(OUT/'rfnet_actual_B1.npy',np.array(dense))
 write(OUT/'pipeline_timing.json',dict(per_car=timings,first_compile_and_warm_seconds=warm_seconds,
  mean={k:float(np.mean([r[k] for r in timings])) for k in timings[0] if k!='object_id'},
  median={k:float(np.median([r[k] for r in timings])) for k in timings[0] if k!='object_id'},
  protocol='B1 sameGPU3, resident partial/mask, synchronized; full API includes output transfer; exclude compile/model load/scoring.'))
 csv_write(OUT/'displacements.csv',displacements);write(OUT/'displacements.json',displacements)
 write(OUT/'cache_and_batch_equivalence.json',dict(B32_independent_batches=batch_replay,per_car=comparisons,
   all100_B32_cache_bitwise=all(r['bitwise_equal'] for r in batch_replay),
   all100_cached_RF_scheduled_bitwise=all(r['cached_RF_matches_scheduled_bitwise'] for r in comparisons),
   B1_coarse_bitwise_count=sum(r['B1_coarse_matches_cache_bitwise'] for r in comparisons),
   B1_pipeline_scheduled_bitwise_count=sum(r['actual_B1_pipeline_matches_scheduled_bitwise'] for r in comparisons)))
 # Fair, same-device B1 CVAE timing; retained primary arrays must replay exactly.
 from team_completion import load_cvae_predictor
 cvae=load_cvae_predictor(checkpoint_path='/scratch/cis5180-team-merlinf/cvae16k_seed0_u050000')
 audited=np.load(OLD/'seed0/prior_predictions.npy',mmap_mode='r');ct=[]
 for i,obj in enumerate(ids):
  p,m=map(jax.device_put,(partial[i:i+1],mask[i:i+1]));key=key_for(2026,obj)[None]
  if i==0:jax.block_until_ready(cvae(p,m,key))
  t=time.perf_counter();xyz=np.asarray(cvae(p,m,key))[0];ct.append(time.perf_counter()-t)
  assert np.array_equal(xyz,audited[i]),'Published CVAE output differs from audited primary'
 write(OUT/'CVAE_latency.json',dict(mean_seconds=float(np.mean(ct)),median_seconds=float(np.median(ct)),per_car_seconds=ct,all100_audited_outputs_bitwise=True))
 # Historical model is restored only for latency; saved historical predictions remain primary.
 from ml_collections import ConfigDict
 from models import build_model
 from scripts.vanilla_matched_evaluation import inference
 import orbax.checkpoint as ocp
 prov=read(ROOT/'runs/vanilla_matched_evaluation_20261104_162101_754937/capacity/provenance.json')
 config=ConfigDict(prov['evaluation_config']);oldfm=build_model(config);target={'model':nnx.state(oldfm)};cp=ocp.PyTreeCheckpointer()
 try:restored=cp.restore(Path(prov['checkpoint'])/'default',args=ocp.args.PyTreeRestore(item=target,partial_restore=True,restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
 finally:cp.close()
 nnx.update(oldfm,restored['model']);oldbefore=state_hash(oldfm)
 historical=np.load(ROOT/'runs/vanilla_matched_evaluation_20261104_162101_754937/capacity/evaluation/validation_predictions.npy',mmap_mode='r')
 ht=[];matches=[];errors=[]
 for i,obj in enumerate(ids):
  seed=int.from_bytes(hashlib.sha256(json.dumps([2026,'val',obj,0],separators=(',',':')).encode()).digest()[:4],'little')
  key=jax.random.key(seed);p,m=map(jax.device_put,(partial[i:i+1],mask[i:i+1]))
  if i==0:jax.block_until_ready(inference('capacity',oldfm,config,p,m,key))
  t=time.perf_counter();xyz=np.asarray(inference('capacity',oldfm,config,p,m,key));assert xyz.shape==(16384,3);ht.append(time.perf_counter()-t)
  matches.append(bool(np.array_equal(xyz,historical[i])));errors.append(float(np.abs(xyz-historical[i]).max()))
 assert state_hash(oldfm)==oldbefore
 write(OUT/'historical_FM_latency.json',dict(mean_seconds=float(np.mean(ht)),median_seconds=float(np.median(ht)),per_car_seconds=ht,
  saved_primary_arrays_unchanged=True,latency_replay_bitwise_count=sum(matches),latency_replay_max_abs_difference=max(errors),
  caveat='Latency uses current documented deterministic-scatter/cuBLAS flags; comparison geometry always uses preserved historical predictions.'))
 counts=dict(Stage1=inventory(fm),RFNet=inventory(rf))
write(OUT/'GPU_inference_complete.json',dict(status='PASS',entry=entry,placement=placement,parameters=counts,peak_process_GPU_bytes=memory.peak,
 no_GT_dataset_file_access_during_fresh_loader_or_inference=True,forbidden_access_attempts=blocked,
 mask_and_repeat_key_pass=True,API_component_composition_bitwise_all100=True,model_states_unchanged=True,
 checkpoint=best,source_checkpoint=api.metadata['stage1_checkpoint'],no_optimizer_steps=True))
print('GPU_FULL_PIPELINE_AND_LATENCY_COMPLETE',flush=True)
