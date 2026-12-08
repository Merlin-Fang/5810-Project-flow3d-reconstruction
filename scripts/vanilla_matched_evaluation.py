"""Read-only retrospective Vanilla evaluation and matched E1/E2 comparisons. No training."""
import argparse
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import shutil,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
RUNS={'capacity':ROOT/'runs/car_fm_capacity_baseline_20261011_174741_628752',
      'wider':ROOT/'runs/car_fm_wider_20261011_192922_218282',
      'E1.1':ROOT/'runs/E1.1_set_pool_20261103_234649_092615',
      'E1.2':ROOT/'runs/E1.2_slice_attention_20261103_234649_112148',
      'E2.1':ROOT/'runs/E2.1_standard_patch_20261104_102130_848746',
      'E2.2':ROOT/'runs/E2.2_anchor_patch_20261104_102130_869500'}
DIAG=ROOT/'runs/diagnostics/E2_conditioning_20261104_151250_430334'
REQUESTED=['02958343/'+s for s in ['f8396813f9b4a1db40171a0815622f3f','bc1f5cf1f280065ce071bb57038d698c','1166b049a7230db9f50f5d46dfed0533']]

def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 import numpy as np
 def conv(v):
  if isinstance(v,np.ndarray):return v.tolist()
  if isinstance(v,np.generic):return v.item()
  if isinstance(v,Path):return str(v)
  raise TypeError(type(v))
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,default=conv,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def csv_write(p,rows):
 import csv
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with Path(p).open('w') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,tuple,dict)) else v for k,v in r.items()})
def log(text):print(datetime.now(timezone.utc).isoformat(),text,flush=True)
def setup():
 from ml_collections import ConfigDict
 from data_processing.dataset import PointCloudDataset,protect_official_test_split
 configs={n:ConfigDict(read(p/'config.json')) for n,p in RUNS.items()}
 protect_official_test_split(configs['capacity'].data_root)
 for c in configs.values():c.data_splits=('train','val');c.use_wandb=False;c.eval_seed=2026;c.eval_seed_protocol='object_hash_v1';c.num_integration_steps=50
 return configs,PointCloudDataset.build(configs['capacity'])
def checkpoint(name):
 candidates=[p for p in (RUNS[name]/'checkpoints/best').iterdir() if p.is_dir() and p.name.isdigit() and (p/'_CHECKPOINT_METADATA').exists()]
 if len(candidates)!=1:raise ValueError('ambiguous/missing best checkpoint: '+name)
 return candidates[0]
def inference(name,m,c,obs,mask,key):
 from src.flow3d.evaluation.evaluate import encode
 from models import sample
 return sample(m,c,encode(m,obs,mask)[0],key,16384)
def gpu(args):
 os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',XLA_PYTHON_CLIENT_PREALLOCATE='false',WANDB_MODE='offline')
 os.environ.setdefault('XLA_FLAGS','--xla_gpu_deterministic_ops=true')
 import numpy as np,jax,jax.numpy as jnp,orbax.checkpoint as ocp
 from flax import nnx
 from models import build_model
 from models.patch_anchor import checkpoint_hash
 from src.flow3d.training.trainer import make_optimizer
 from src.flow3d.training.checkpoints import restore_model_parameters
 from src.flow3d.training.device_monitor import DeviceMonitor
 from src.flow3d.evaluation.evaluate import evaluation_key
 from src.flow3d.evaluation.metrics import chamfer_distance as cd
 from data_processing.batching import batch_to_model_arrays
 configs,dataset=setup();out=args.output;ids=list(dataset.val_ids);assert len(ids)==100
 oldcohort=read(DIAG/'cohorts.json');assert ids==oldcohort['validation_ids']
 reference={r['object_id']:r for r in read(RUNS['E1.2']/'validation_comparison.json')['per_cloud']}
 for i,obj in enumerate(ids):
  key=np.asarray(jax.random.key_data(evaluation_key(configs['capacity'],obj,i))).tolist()
  assert key==reference[obj]['generation_key']
  for name in ['E2.1','E2.2']:
   saved=read(RUNS[name]/'validation_comparison.json');row=next(r for r in saved['per_cloud'] if r['object_id']==obj);assert key==row['generation_key']
 monitor=DeviceMonitor(args.gpu,out/'gpu_telemetry.jsonl');write(out/'validation_ids.json',ids)
 # Shared observations/masks are saved once; GT arrays remain referenced in the immutable dataset.
 shared=out/'shared_inputs';shared.mkdir(exist_ok=True)
 for index,obj in enumerate(ids):
  ex=dataset.example('val',obj,view=0);short=obj.split('/')[-1];mask=np.arange(2048)<len(ex.observation)
  np.save(shared/(short+'_partial.npy'),ex.observation);np.save(shared/(short+'_mask.npy'),mask)
  row=dataset._pair_rows['val'][obj,0];start,end=map(int,dataset.offsets['val'][row:row+2])
  write(shared/(short+'.json'),dict(object_id=obj,view=0,partial_xyz=str(shared/(short+'_partial.npy')),validity_mask=str(shared/(short+'_mask.npy')),padded_width=2048,valid_points=len(ex.observation),padding='zero; prefix mask, no point removal',gt_reference_id=obj,gt_array=str(dataset.path/'val_complete.npy'),gt_row=index,gt_xyz_sha256=hashlib.sha256(ex.target.tobytes()).hexdigest(),partial_source_array=str(dataset.path/'val_partial.npy'),partial_source_offsets=[start,end],data_fingerprint=dataset.manifest['fingerprint'],coordinates='as_released'))
 protocol=dict(validation_ids=ids,view=0,num_points=16384,euler_steps=50,seed=2026,seed_protocol='object_hash_v1',seed_definition='little-endian uint32 from first 4 SHA256 bytes of compact JSON [2026,"val",object_id,0]; jax.random.key(integer)',keys_verified_against='E1.2 and both E2 validation_comparison.json records',native_coordinates=True,data_fingerprint=dataset.manifest['fingerprint'],no_test_data=True,no_training=True,source_distributions='Vanilla/E1 standard Gaussian; E2.1 standard Gaussian; E2.2 predicted anchor + .061*same base Gaussian')
 write(out/'evaluation_protocol.json',protocol)
 def restore_state(path,target):
  cp=ocp.PyTreeCheckpointer()
  try:return cp.restore(path/'default',args=ocp.args.PyTreeRestore(item=target,partial_restore=True,restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
  finally:cp.close()
 def arrays(module):
  return {str(path):np.asarray(value).copy() for path,value in jax.tree_util.tree_flatten_with_path(nnx.state(module))[0]}
 audit=[];provenance={};loaded={}
 # Historical optimizer moments and 45K->60K changes: restore only, never update.
 for name in ['capacity','wider','E1.1','E1.2','E2.1','E2.2']:
  monitor.check();c=configs[name];best=checkpoint(name);log('Restoring '+name+' '+str(best))
  m=build_model(c);is_patch=name.startswith('E2.');enc=m.geometry.encoder if is_patch else m.encoder
  geometry_before=arrays(m.geometry) if is_patch else None
  target={'model':nnx.state(m)};restored=restore_state(best,target);nnx.update(m,restored['model'])
  enc_best=arrays(enc);param_count=sum(x.size for x in jax.tree.leaves(nnx.state(m,nnx.Param)));encoder_params=sum(x.size for x in jax.tree.leaves(nnx.state(enc,nnx.Param)))
  optimizer,_=make_optimizer(m,c)
  try:
   restored_opt=restore_state(best,{'optimizer':nnx.state(optimizer)});nnx.update(optimizer,restored_opt['optimizer'])
   enc_moments=[]
   for path,v in jax.tree_util.tree_flatten_with_path(nnx.state(optimizer))[0]:
    if 'encoder' in str(path):
     value=np.asarray(v)
     if np.issubdtype(value.dtype,np.floating):enc_moments.append(dict(path=str(path),shape=value.shape,l2=float(np.linalg.norm(value)),nonzero=bool(np.any(value!=0))))
   opt_count=int(optimizer.step[...]);opt_error=None
  except Exception as exc:enc_moments=[];opt_count=None;opt_error=repr(exc)
  comparison_path=RUNS[name]/'checkpoints/rolling'/('60000' if best.name=='45000' else '45000')
  prior=build_model(c);nnx.update(prior,restore_state(comparison_path,{'model':nnx.state(prior)})['model']);enc_prior=arrays(prior.geometry.encoder if is_patch else prior.encoder)
  assert enc_best.keys()==enc_prior.keys()
  diffs=[enc_best[k].astype(np.float64)-enc_prior[k].astype(np.float64) for k in enc_best]
  delta=float(np.sqrt(sum(np.square(x).sum() for x in diffs)));changed=sum(not np.array_equal(enc_best[k],enc_prior[k]) for k in enc_best)
  same_geometry=all(np.array_equal(geometry_before[k],arrays(m.geometry)[k]) for k in geometry_before) if is_patch else None
  historical=read(RUNS[name]/'environment.json');archived=RUNS[name]/'code/src/flow3d/training/trainer.py'
  record=dict(model=name,best_checkpoint=best,compared_checkpoint=comparison_path,trainable_total_parameters=param_count,encoder_trainable_parameters=encoder_params,encoder_state_leaves=len(enc_best),encoder_changed_leaves_45k_to_60k=changed,encoder_l2_change_45k_to_60k=delta,encoder_max_abs_change_45k_to_60k=max(float(abs(x).max()) for x in diffs),encoder_optimizer_moment_arrays=len(enc_moments),encoder_nonzero_moment_arrays=sum(r['nonzero'] for r in enc_moments),encoder_optimizer_moment_l2=float(np.sqrt(sum(r['l2']**2 for r in enc_moments))),optimizer_saved_step=opt_count,optimizer_restore_error=opt_error,frozen_geometry_equals_common_checkpoint=same_geometry,encoder_moment_details=enc_moments,historical_packages=historical['packages'],archived_trainer=str(archived),status='VERIFIED' if opt_error is None else 'WEIGHT_CHANGE_VERIFIED_OPTIMIZER_RESTORE_FAILED')
  if is_patch:assert encoder_params==0 and changed==0 and same_geometry and len(enc_moments)==0
  else:assert encoder_params>0 and changed>0 and (opt_error is not None or any(r['nonzero'] for r in enc_moments))
  audit.append(record);write(out/'encoder_trainability_audit.json',audit)
  provenance[name]=dict(run_dir=RUNS[name],checkpoint=best,checkpoint_sha256=checkpoint_hash(best),parameters=param_count,historical_config=read(RUNS[name]/'config.json'),evaluation_config=c.to_dict())
  if name in ['capacity','wider','E1.2']:loaded[name]=m
  del prior,optimizer
 # Fresh evaluation for both Vanilla models; reuse only compatible existing E1 point arrays.
 for name in ['capacity','wider','E1.2']:
  m=loaded[name];c=configs[name];destination=out/name;destination.mkdir(exist_ok=True);predictions=[];records=[];source_entries=[]
  mapping={}
  if name=='E1.2':
   saved=read(RUNS[name]/'validation_comparison.json')
   for label,row in saved['selected_examples'].items():mapping[row['object_id']]=RUNS[name]/'evaluation'/f'{label}_prediction.npy'
   for obj in ids:
    path=RUNS[name]/'evaluation'/f'{obj.split("/")[-1]}_seed_2026_steps_50.npy'
    if path.exists():mapping[obj]=path
  log('100-car matched evaluation '+name)
  pointdir=destination/'evaluation/predictions';pointdir.mkdir(parents=True,exist_ok=True)
  for i,obj in enumerate(ids):
   monitor.check();key=evaluation_key(c,obj,i);short=obj.split('/')[-1];obs,mask,_=batch_to_model_arrays(dataset.batch('val',[(obj,0)]),width=2048)
   if obj in mapping:
    prediction=np.load(mapping[obj]);seconds=None;origin=str(mapping[obj]);reused=True
   else:
    obs,mask=jax.device_put(obs),jax.device_put(mask)
    if i==0:
     for _ in range(2):inference(name,m,c,obs,mask,key).block_until_ready()
    start=time.perf_counter();prediction=inference(name,m,c,obs,mask,key);prediction.block_until_ready();seconds=time.perf_counter()-start;prediction=np.asarray(prediction);origin='fresh checkpoint inference';reused=False
   assert prediction.shape==(16384,3) and np.isfinite(prediction).all()
   predictions.append(prediction)
   if name in ['capacity','wider']:np.save(pointdir/(short+'.npy'),prediction)
   row=dict(object_id=obj,view=0,seed=2026,generation_key=np.asarray(jax.random.key_data(key)).tolist(),euler_steps=50,checkpoint=str(checkpoint(name)),prediction_npy=str(pointdir/(short+'.npy')) if name!='E1.2' else None,partial_metadata=str(shared/(short+'.json')),gt_reference_id=obj,inference_seconds=seconds,reused_prediction=reused,prediction_origin=origin,**cd(prediction,dataset.ground_truth('val',obj)))
   records.append(row)
   if (i+1)%25==0:log(name+' '+str(i+1)+'/100')
  np.save(destination/'evaluation/validation_predictions.npy',np.array(predictions));write(destination/'evaluation/validation_ids.json',ids);write(destination/'per_object_metrics.json',records);csv_write(destination/'per_object_metrics.csv',records)
  metrics={k:float(np.mean([r[k] for r in records])) for k in ['chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction']}
  metric_distribution={k:dict(mean=metrics[k],median=float(np.median([r[k] for r in records])),std=float(np.std([r[k] for r in records])),p10=float(np.quantile([r[k] for r in records],.1)),p90=float(np.quantile([r[k] for r in records],.9))) for k in metrics}
  write(destination/'summary.json',dict(status='COMPLETE',checkpoint=checkpoint(name),parameters=provenance[name]['parameters'],n_clouds=100,metrics=metrics,metric_distributions=metric_distribution,reused=sum(r['reused_prediction'] for r in records),fresh=sum(not r['reused_prediction'] for r in records),test_evaluated=False))
  write(destination/'provenance.json',provenance[name])
 # Fixed-noise comparisons reuse completed E2 diagnosis for existing models.
 fixed=out/'fixed_noise';fixed.mkdir(exist_ok=True);fixed_protocol=read(DIAG/'fixed_noise_protocol.json');cohort=oldcohort['diversity_ids'];reference_obj=fixed_protocol['reference_object'];key=evaluation_key(configs['capacity'],reference_obj,0)
 assert np.asarray(jax.random.key_data(key)).tolist()==fixed_protocol['key']
 fixed_sources={}
 for name in ['capacity','wider','E1.2','E2.1','E2.2']:
  fixed_sources[name]=[]
  for obj in cohort:
   i=ids.index(obj);oldname='vanilla' if name=='capacity' else name;old=DIAG/'fixed_noise'/f'{oldname}_{i:03d}.npy'
   if name in ['capacity','E2.1','E2.2'] and old.exists():fixed_sources[name].append(dict(object_id=obj,array=str(old),reused=True))
   else:
    obs,mask,_=batch_to_model_arrays(dataset.batch('val',[(obj,0)]),width=2048);p=np.asarray(inference(name,loaded[name],configs[name],jax.device_put(obs),jax.device_put(mask),key));path=fixed/f'{name}_{i:03d}.npy';np.save(path,p);fixed_sources[name].append(dict(object_id=obj,array=str(path),reused=False))
 write(out/'fixed_noise_protocol.json',dict(**fixed_protocol,cohort=cohort,prediction_sources=fixed_sources))
 # Additional validation of cache identity and original result consistency.
 cached=np.load(DIAG/'vanilla_validation_predictions.npy',mmap_mode='r');fresh=np.load(out/'capacity/evaluation/validation_predictions.npy',mmap_mode='r')
 difference=float(np.max(abs(cached-fresh)));assert difference<2e-5
 write(out/'cache_consistency.json',dict(capacity_matches_previous_diagnosis_max_abs=difference,no_old_prediction_written=True))
 write(out/'checkpoint_provenance.json',provenance);write(out/'gpu_complete.json',dict(status='PASS',physical_gpu=args.gpu,monitor=monitor.summary(),optimizer_updates_executed=0,test_accessed=False));monitor.close();log('GPU inference and read-only optimizer/weight audit complete')


def render(args):
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from src.flow3d.evaluation.e1 import geometry_image
 configs,dataset=setup();out=args.output;name=args.model;dest=out/name;rows=read(dest/'per_object_metrics.json');preds=np.load(dest/'evaluation/validation_predictions.npy',mmap_mode='r')
 images=dest/'evaluation/images';images.mkdir(parents=True,exist_ok=True);ordered=sorted(rows,key=lambda r:r['chamfer_l1']);chosen={k:v for k,v in zip(['strong','median','poor'],[ordered[0],ordered[50],ordered[-1]])};index=[]
 for i,row in enumerate(rows):
  obj=row['object_id'];p=images/(obj.split('/')[-1]+'.png');geometry_image(dataset.example('val',obj,view=0),preds[i],p,title=f'{name} Vanilla | {obj} | seed 2026 | Euler 50 | CD {row["chamfer_l1"]:.6f}');index.append(dict(object_id=obj,image=str(p),prediction=row['prediction_npy'],partial_metadata=row['partial_metadata']))
  if (i+1)%25==0:log('render '+name+' '+str(i+1)+'/100')
 for label,row in chosen.items():
  i=next(j for j,r in enumerate(rows) if r['object_id']==row['object_id']);source=images/(row['object_id'].split('/')[-1]+'.png');shutil.copy2(source,dest/'evaluation'/f'{label}_geometry.png');np.save(dest/'evaluation'/f'{label}_prediction.npy',preds[i]);geometry_image(dataset.example('val',row['object_id']),preds[i],dest/'evaluation'/f'{label}_section_x.png',title=f'{name} {label} | native abs(x)<.025',section=True)
 fig,axes=plt.subplots(3,1,figsize=(12,24))
 for ax,(label,row) in zip(axes,chosen.items()):ax.imshow(plt.imread(dest/'evaluation'/f'{label}_geometry.png'));ax.set_title(label+' | '+row['object_id']);ax.axis('off')
 fig.tight_layout();fig.savefig(dest/'evaluation/strong_median_poor_grid.png',dpi=160);plt.close(fig)
 write(dest/'evaluation/image_index.json',index);write(dest/'selected_examples.json',chosen);write(dest/'render_complete.json',dict(status='PASS',per_object_images=100,views=[[25,45],[15,135]],visualization_function='src.flow3d.evaluation.e1.geometry_image -> data_processing.visualization.plot_clouds',all_gt_and_partial_geometry_as_released=True));log('all images complete '+name)


def analyze(args):
 """CPU-only matched geometry statistics; reuse the completed E2 diagnostics."""
 import csv
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from data_processing.visualization import plot_clouds,spacing_summary
 from scripts.e2_conditioning_diagnosis import local_surface
 from src.flow3d.evaluation.metrics import chamfer_distance as cd
 configs,dataset=setup();out=args.output;ids=read(out/'validation_ids.json')
 names=['capacity','wider','E1.2','E2.1','E2.2'];metric_keys=['chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction']
 assert ids==list(dataset.val_ids) and len(ids)==100
 preds={n:np.load((out/n if n in names[:3] else RUNS[n])/'evaluation/validation_predictions.npy',mmap_mode='r') for n in names}
 for n,p in preds.items():assert p.shape==(100,16384,3) and np.isfinite(p).all()
 targets=[np.asarray(dataset.ground_truth('val',obj)) for obj in ids]
 metrics={n:read(out/n/'per_object_metrics.json') for n in names[:3]}
 for n in names[3:]:
  old=read(RUNS[n]/'validation_comparison.json');metrics[n]=old['per_cloud']
 for n in names:assert [r['object_id'] for r in metrics[n]]==ids
 def descriptor(p):
  lo,hi=np.quantile(p,[.01,.99],axis=0);span=hi-lo
  length,width=max(span[0],span[2]),min(span[0],span[2]);height=span[1]
  return dict(raw_min_xyz=p.min(0),raw_max_xyz=p.max(0),raw_bbox_xyz=np.ptp(p,axis=0),robust_bbox_xyz=span,
              L=float(length),W=float(width),H=float(height),L_over_W=float(length/width),H_over_L=float(height/length),H_over_W=float(height/width))
 descriptors={'GT':[descriptor(p) for p in targets]}
 descriptors.update({n:[descriptor(p) for p in preds[n]] for n in names})
 ratios=['L_over_W','H_over_L','H_over_W'];dimensions=['L','W','H'];desckeys=dimensions+ratios
 gt=np.array([[r[k] for k in desckeys] for r in descriptors['GT']])
 # Groups depend only on GT. Labels describe proportions, not semantic subclasses.
 tall=np.flatnonzero(gt[:,4]>=np.quantile(gt[:,4],.9));long=np.flatnonzero(gt[:,3]>=np.quantile(gt[:,3],.9))
 logratio=np.log(gt[:,[3,4]]);z=(logratio-np.median(logratio,axis=0))/logratio.std(0)
 ordinary=np.argsort(np.square(z).sum(1),kind='stable')[:10]
 groups={'all':np.arange(100),'tall_top_decile':tall,'elongated_top_decile':long,'ordinary_near_median_10':ordinary}
 selection={};
 def add(index,reason):selection.setdefault(ids[int(index)],[]).append(reason)
 for obj in REQUESTED:
  if obj in ids:add(ids.index(obj),'requested')
 for i in np.argsort(-gt[:,4],kind='stable')[:2]:add(i,'highest_GT_H/L')
 for i in np.argsort(-gt[:,3],kind='stable')[:2]:add(i,'highest_GT_L/W')
 for i in np.argsort(-z.sum(1),kind='stable')[:2]:add(i,'high_combined_GT_log_proportions')
 for i in ordinary[:2]:add(i,'ordinary_GT_proportions')
 for n in names[:2]:
  for label,r in read(out/n/'selected_examples.json').items():add(ids.index(r['object_id']),n+'_'+label)
 write(out/'shape_selection.json',dict(definition='1st–99th percentile native coordinate spans; Y vertical, L=max(X,Z), W=min(X,Z), H=Y',thresholds=dict(tall_H_over_L=float(np.quantile(gt[:,4],.9)),elongated_L_over_W=float(np.quantile(gt[:,3],.9))),groups={g:[ids[i] for i in ii] for g,ii in groups.items()},selected=[dict(object_id=obj,reasons=why,gt=descriptors['GT'][ids.index(obj)]) for obj,why in selection.items()],requested_missing=[obj for obj in REQUESTED if obj not in ids]))
 oldsurfaces={(r['model'],r['object_id']):r for r in read(DIAG/'surface_statistics.json')}
 surface=[];rows=[];shape_summary={};surface_summary={};overall={};group_summary=[]
 for n in ['GT']+names:
  log('shape/surface '+n);clouds=targets if n=='GT' else preds[n];nr=[]
  for i,(obj,p) in enumerate(zip(ids,clouds)):
   old=oldsurfaces.get(('vanilla' if n=='capacity' else n,obj))
   # Capacity identity was verified by fresh inference; E2 uses the original arrays.
   s={k:v for k,v in old.items() if k.startswith(('local_','mean_knn','prediction_gt','off_surface','gt_local'))} if old else local_surface(p,None if n=='GT' else targets[i])
   record=dict(model=n,object_id=obj,**s,**spacing_summary(p),**descriptors[n][i]);surface.append(record);nr.append(record)
   if n!='GT':
    row=dict(validation_index=i,**{k:metrics[n][i][k] for k in metric_keys},**record,
             **{k+'_error':descriptors[n][i][k]-descriptors['GT'][i][k] for k in desckeys})
    rows.append(row)
  numeric=[k for k,v in nr[0].items() if np.isscalar(v) and not isinstance(v,str)]
  surface_summary[n]={k:float(np.mean([r[k] for r in nr])) for k in numeric}
  ds=np.array([[r[k] for k in desckeys] for r in descriptors[n]])
  shape_summary[n]={k:dict(mean=float(ds[:,j].mean()),std=float(ds[:,j].std()),gt_mean=float(gt[:,j].mean()),gt_std=float(gt[:,j].std()),std_ratio_to_GT=float(ds[:,j].std()/gt[:,j].std()),correlation_with_GT=float(np.corrcoef(ds[:,j],gt[:,j])[0,1]),mae=float(abs(ds[:,j]-gt[:,j]).mean()),rmse=float(np.sqrt(np.square(ds[:,j]-gt[:,j]).mean())),relative_mae=float((abs(ds[:,j]-gt[:,j])/gt[:,j]).mean()),signed_bias=float((ds[:,j]-gt[:,j]).mean())) for j,k in enumerate(desckeys)}
  if n!='GT':
   overall[n]={k:float(np.mean([r[k] for r in metrics[n]])) for k in metric_keys}
   for group,ii in groups.items():
    group_summary.append(dict(model=n,group=group,count=len(ii),**{k:float(np.mean([metrics[n][i][k] for i in ii])) for k in metric_keys},
                              **{k+'_mean':float(ds[ii,j].mean()) for j,k in enumerate(desckeys)},
                              **{k+'_GT_mean':float(gt[ii,j].mean()) for j,k in enumerate(desckeys)},
                              **{k+'_bias':float((ds[ii,j]-gt[ii,j]).mean()) for j,k in enumerate(desckeys)},
                              **{k+'_mae':float(abs(ds[ii,j]-gt[ii,j]).mean()) for j,k in enumerate(desckeys)}))
 write(out/'surface_statistics.json',surface);csv_write(out/'surface_statistics.csv',surface)
 write(out/'surface_summary.json',surface_summary);write(out/'shape_summary.json',shape_summary);write(out/'shape_groups.json',group_summary)
 write(out/'per_object_matched.json',rows);csv_write(out/'per_object_matched.csv',rows)
 paired={};rng=np.random.default_rng(2026)
 for a in names:
  for b in names:
   if a==b:continue
   delta=np.array([r['chamfer_l1'] for r in metrics[a]])-np.array([r['chamfer_l1'] for r in metrics[b]])
   bootstrap=delta[rng.integers(0,100,(10000,100))].mean(1)
   paired[a+'_minus_'+b]=dict(mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),improved_objects=int(np.sum(delta<0)),regressed_objects=int(np.sum(delta>0)),tied_objects=int(np.sum(delta==0)),bootstrap_mean_delta_95pct=np.quantile(bootstrap,[.025,.975]),bootstrap_unit='validation object; 10000 draws, one model seed, descriptive not training-run uncertainty')
 write(out/'paired_comparisons.json',paired);write(out/'matched_summary.json',overall)
 # Human-readable 100-row table; machine-readable rows include directional/surface/shape errors.
 table=['# All 100 matched validation cars','', 'CD-L1 in released coordinates. Complete directional, shape and surface metrics: [CSV](per_object_matched.csv).','', '| Object ID | GT L/W | GT H/L | Capacity | Wider | E1.2 | E2.1 | E2.2 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for i,obj in enumerate(ids):table.append('| '+obj+' | '+f'{gt[i,3]:.3f} | {gt[i,4]:.3f} | '+' | '.join(f'{metrics[n][i]["chamfer_l1"]:.6f}' for n in names)+' |')
 (out/'per_object_matched.md').write_text('\n'.join(table)+'\n')
 # Direct serialized metadata evidence complements restored optimizer templates.
 direct=[]
 for r in read(out/'encoder_trainability_audit.json'):
  p=Path(r['best_checkpoint'])/'default/_METADATA';meta=read(p)['tree_metadata'];keys=[k for k in meta if "'optimizer'" in k and "'encoder'" in k]
  direct.append(dict(model=r['model'],metadata=str(p),encoder_optimizer_entries=len(keys),encoder_mu_entries=sum("'mu'" in k for k in keys),encoder_nu_entries=sum("'nu'" in k for k in keys),sample_paths=keys[:2]))
 write(out/'serialized_optimizer_evidence.json',direct)
 # Fixed-noise matrices: reuse the old three-model/GT computations verbatim.
 fixed=read(out/'fixed_noise_protocol.json');cohort=fixed['cohort'];nfix=len(cohort);allpairs=[];matrices={};ownmats={}
 with (DIAG/'pairwise_distances.csv').open() as f:oldpairs=list(csv.DictReader(f))
 for name in ['GT']+names:
  log('fixed-noise diversity '+name);matrix=np.zeros((nfix,nfix));own=np.zeros((nfix,nfix));oldname='vanilla' if name=='capacity' else name
  source=[r for r in oldpairs if r['model']==oldname]
  if source:
   assert len(source)==nfix*nfix
   for r in source:
    i,j=cohort.index(r['object_A']),cohort.index(r['object_B']);matrix[i,j]=float(r['pred_pred_cd']);own[i,j]=float(r['pred_A_gt_B_cd'])
  else:
   clouds=[np.load(r['array']) for r in fixed['prediction_sources'][name]]
   for i in range(nfix):
    for j in range(i+1,nfix):matrix[i,j]=matrix[j,i]=cd(clouds[i],clouds[j])['chamfer_l1']
    for j in range(nfix):own[i,j]=cd(clouds[i],targets[ids.index(cohort[j])])['chamfer_l1']
  matrices[name]=matrix;ownmats[name]=own
  for i in range(nfix):
   for j in range(nfix):allpairs.append(dict(model=name,object_A=cohort[i],object_B=cohort[j],pred_pred_cd=matrix[i,j],pred_A_gt_B_cd=own[i,j],reused_prior_diagnosis=bool(source)))
 diversity={};offmask=~np.eye(nfix,dtype=bool);gm=matrices['GT'][np.triu_indices(nfix,1)]
 for name in ['GT']+names:
  values=matrices[name][np.triu_indices(nfix,1)];own=ownmats[name]
  clouds=[targets[ids.index(obj)] for obj in cohort] if name=='GT' else [np.load(r['array']) for r in fixed['prediction_sources'][name]]
  dims=np.array([descriptor(p)['robust_bbox_xyz'] for p in clouds]);gd=np.array([descriptor(targets[ids.index(obj)])['robust_bbox_xyz'] for obj in cohort])
  diversity[name]=dict(mean_pairwise_cd=float(values.mean()),pairwise_cd_quantiles=np.quantile(values,[.1,.5,.9]),ratio_to_GT=float(values.mean()/gm.mean()),own_gt_cd=float(np.diag(own).mean()),other_gt_cd=float(own[offmask].mean()),own_gt_nearest_retrieval_fraction=float(np.mean(own.argmin(1)==np.arange(nfix))),own_better_than_other_fraction=float((np.diag(own)[:,None]<own)[offmask].mean()),bbox_variance_ratio_to_GT=float(np.square(dims.std(0)).sum()/np.square(gd.std(0)).sum()),bbox_std_amplitude_ratio_to_GT=float(np.sqrt(np.square(dims.std(0)).sum()/np.square(gd.std(0)).sum())))
 write(out/'fixed_noise_diversity.json',diversity);csv_write(out/'fixed_noise_pairwise.csv',allpairs)
 # Seven-column, two-angle figures use the established helper and global shared limits.
 dest=out/'comparisons';dest.mkdir(exist_ok=True);index=[]
 extent=max(.05,max(float(abs(p).max()) for obj in selection for p in [dataset.example('val',obj).observation,targets[ids.index(obj)]]+[preds[n][ids.index(obj)] for n in names]))*1.05
 for obj,reasons in selection.items():
  i=ids.index(obj);clouds={'Partial Observation':dataset.example('val',obj).observation,'Ground Truth':targets[i]}
  clouds.update({{'capacity':'Vanilla capacity','wider':'Vanilla wider'}.get(n,n):preds[n][i] for n in names})
  path=dest/(obj.split('/')[-1]+'_matched.png');fig=plot_clouds(clouds,point_size=.7,title=f'{obj} | seed 2026 | Euler 50 | GT L/W={gt[i,3]:.3f}, H/L={gt[i,4]:.3f}')
  for ax in fig.axes:ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent),xticks=np.linspace(-extent,extent,5),yticks=np.linspace(-extent,extent,5),zticks=np.linspace(-extent,extent,5))
  fig.savefig(path,dpi=160);plt.close(fig)
  section={n:p[abs(p[:,0])<.025] for n,p in clouds.items()};sp=dest/(obj.split('/')[-1]+'_section_x.png')
  if all(len(p) for p in section.values()):
   fig=plot_clouds(section,point_size=.7,title=obj+' | native abs(x)<.025')
   for ax in fig.axes:ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent),xticks=np.linspace(-extent,extent,5),yticks=np.linspace(-extent,extent,5),zticks=np.linspace(-extent,extent,5))
   fig.savefig(sp,dpi=160);plt.close(fig)
  else:sp=None
  index.append(dict(object_id=obj,reasons=reasons,image=str(path),section_image=str(sp) if sp else None,gt=descriptors['GT'][i],CD_L1={n:metrics[n][i]['chamfer_l1'] for n in names}))
  log('matched panels '+obj)
 write(dest/'image_index.json',dict(common_axis_extent=extent,views=[[25,45],[15,135]],vertical_axis='y',column_order=list(clouds),objects=index))
 # Compact whole-cohort figures.
 fig,axes=plt.subplots(2,3,figsize=(14,9))
 for ax,key in zip(axes.ravel(),desckeys):
  x=np.array([r[key] for r in descriptors['GT']]);vals=[np.array([r[key] for r in descriptors[n]]) for n in names];lo=min(x.min(),min(v.min() for v in vals));hi=max(x.max(),max(v.max() for v in vals));ax.plot([lo,hi],[lo,hi],color='gray',linestyle='--')
  for n,v in zip(names,vals):ax.scatter(x,v,s=12,alpha=.5,label=n)
  ax.set(xlabel='GT '+key,ylabel='Predicted '+key,xlim=(lo,hi),ylim=(lo,hi));ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(out/'shape_recovery.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4))
 for ax,key,label in zip(axes,['off_surface_002','local_thickness_2sqrt_lambda_min','spacing_median'],['Fraction >0.02 from GT','Local thickness (32-NN PCA)','Median nearest-other spacing']):
  ns=names if key.startswith('off') else ['GT']+names;ax.bar(ns,[surface_summary[n][key] for n in ns]);ax.set_title(label);ax.tick_params(axis='x',rotation=35)
 fig.tight_layout();fig.savefig(out/'surface_comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,key,title in zip(axes,['ratio_to_GT','own_better_than_other_fraction'],['Fixed-noise pairwise CD / GT diversity','Own GT closer than other GT (132 ordered comparisons)']):ax.bar(names,[diversity[n][key] for n in names]);ax.set_title(title);ax.set_ylim(0,1.05)
 fig.tight_layout();fig.savefig(out/'fixed_noise_diversity.png',dpi=160);plt.close(fig)
 write(out/'analysis_complete.json',dict(status='PASS',validation_objects=100,models=names,matched_objects=len(index),requested_missing=[obj for obj in REQUESTED if obj not in ids],surface_rows=len(surface),matched_metric_rows=len(rows),fixed_noise_cohort=nfix,training_updates=0,prior_E2_diagnostics_reused=True))
 log('CPU analysis and matched panels complete')


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['gpu','render','analyze']);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=3);p.add_argument('--model',choices=['capacity','wider']);a=p.parse_args()
 if not a.output.exists():raise ValueError('prepare isolated output root first')
 if a.phase=='gpu':gpu(a)
 elif a.phase=='render':render(a)
 else:analyze(a)
if __name__=='__main__':main()
