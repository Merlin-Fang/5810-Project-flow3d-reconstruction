"""Read-only completed-run audit and exact CPU geometry analysis; no training."""
import os
os.environ['JAX_PLATFORMS']='cpu';os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,csv,itertools,datetime,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));OUT=Path(__file__).resolve().parent;RUN=ROOT/'runs/CIS5180_final_20261118_020617_812125'
from experiments.cis5180_16k.data import Data,read,write,digest
from experiments.cis5180_16k.integrity import verify_sources
from experiments.cis5180_16k.engine import source_hashes
from experiments.cis5180_final.common import verify_launch_sources

def csv_save(path,rows):
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metric(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    pd=cKDTree(b).query(a,workers=1)[0];gd=cKDTree(a).query(b,workers=1)[0]
    return .5*(pd.mean()+gd.mean()),pd,gd
def shape(p):
    ext=np.percentile(p,95,axis=0)-np.percentile(p,5,axis=0);length=max(ext[0],ext[2]);width=min(ext[0],ext[2]);height=ext[1]
    return dict(length90=float(length),width90=float(width),height90=float(height),width_length_ratio=float(width/length),height_length_ratio=float(height/length))
def numeric_summary(rows):
    fields=[k for k,v in rows[0].items() if isinstance(v,(float,int)) and k not in ['index','seed','view']]
    r={k:float(np.nanmean([x[k] for x in rows])) for k in fields};r['median_CD_L1']=float(np.median([x['CD_L1'] for x in rows]));r['per_car_SD_CD_L1']=float(np.std([x['CD_L1'] for x in rows]))
    return r
def bootstrap(delta):
    delta=np.asarray(delta);rng=np.random.default_rng(5180);v=np.mean(delta[rng.integers(0,len(delta),(20000,len(delta)))],axis=1)
    return dict(mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),fraction_new_better=float((delta<0).mean()),mean_delta_95CI=np.percentile(v,[2.5,97.5]).tolist(),unit='paired car, conditional on checkpoints; not training-seed uncertainty')

verify_sources();verify_launch_sources(RUN);config=read(RUN/'CIS5180_cvae_seed0/config.json');data=Data(config,verify=True);ids=list(data.dataset.val_ids)
GT=np.asarray(data.dataset.points['val']);partials=[data.validation(i)[0][0][data.validation(i)[1][0]] for i in range(100)]
regions=[]
for p,g in zip(partials,GT):regions.append(dict(lower=g[:,1]<=np.quantile(g[:,1],.25),missing=cKDTree(p).query(g,workers=1)[0]>.03))
write(OUT/'protocol.json',dict(validation_ids=ids,view=0,output_points=16384,reference_points=16384,data_fingerprint=data.fingerprint,prior_only_primary=True,
    inference_base_seed=2026,noise='SHA256(object_id|view0) first4 bytes little-endian; fold_in(PRNGKey2026,hash); per-object keys[B,2]',
    selected_rule='Each independently trained seed uses its immutable predeclared best full100car seed2026 prior-CD-L1 checkpoint; ties earliest; no seed/sample best-of-K',
    coverage_thresholds=[.02,.04],lower_body='GT Y<=per-car25th percentile Y; geometric lower-body proxy, not wheel segmentation',missing_region='GT nearest released partial point distance>.03 native units',
    latent_sampling='Eight independent base seeds2026..2033 for each of the unchanged eight-object historical visual cohort',
    canonical_CD_L1='half sum of equally normalized Euclidean NN means; float64 cKDTree',canonical_CD_L2='half sum of squared NN means',shape_proportions='5th–95th axis extents, height=Y; length=max(X,Z), width=min(X,Z)',official_test_access=False))

protection={}
for seed in range(3):
 for p in (RUN/f'CIS5180_cvae_seed{seed}').rglob('*'):
  if p.is_file():s=p.stat();protection[str(p.relative_to(ROOT))]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
for rel in [*read(ROOT/'experiments/cis5180_16k/source_manifest.json'),*read(RUN/'runtime_revision.json')['runtime_launch_source_hashes']]:
 p=ROOT/rel;s=p.stat();protection[rel]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=digest(p))
write(OUT/'preservation_before.json',protection)

audit=[];curves={}
for seed in range(3):
 run=RUN/f'CIS5180_cvae_seed{seed}';c=read(run/'config.json');assert c['seed']==seed and c['source_hashes']==source_hashes() and c['horizon']==60000 and c['batch_size']==4
 assert c['xla_flags']==config['xla_flags'] and c['launch_source_hashes']==read(RUN/'manifest.json')['launch_source_hashes']
 success=read(run/'SUCCESS.json');final=read(run/'final.json');best=read(run/'best.json');initial=read(run/'initialization.json')
 assert success['completed_updates']==60000 and final['updates']==60000 and final['presentations']==240000 and not initial['pretrained']
 assert best['checkpoint']['path']==success['best_checkpoint'] and final['path']==success['final_checkpoint']
 checkpoints=[]
 for p in sorted((run/'checkpoints').glob('update_*')):
  receipt=read(p/'receipt.json');assert receipt['config_sha256']==digest(run/'config.json');assert receipt['cursor']['data_fingerprint']==data.fingerprint
  meta=read(p/'state/_METADATA')['tree_metadata'];keys=' '.join(meta)
  assert all(x in keys for x in ['model','optimizer','key','updates','presentations'])
  assert 'mu' in keys and 'nu' in keys and (p/'state/manifest.ocdbt').is_file() and (p/'state/_CHECKPOINT_METADATA').is_file()
  checkpoints.append(receipt['updates'])
 assert checkpoints==list(range(0,60001,1000))
 rows=[]
 for p in sorted(run.glob('metrics_attempt_*.jsonl')):rows.extend(json.loads(line) for line in p.read_text().splitlines())
 bystep={x['step']:x for x in rows};assert sorted(bystep)==list(range(1,60001));assert len(rows)==60000
 rows=[bystep[i] for i in range(1,60001)];assert all(x['finite'] and np.isfinite(x['loss']) and np.isfinite(x['gradient_norm']) for x in rows)
 assert all(x['pairs']==4*x['step'] for x in rows)
 val=[read(p) for p in sorted((run/'validation').glob('*_seed_2026/summary.json'))];winner=min(val,key=lambda x:(x['mean_CD_L1'],x['updates']));assert winner['updates']==best['checkpoint']['updates']
 exits=[read(p) for p in (RUN/'cvae').glob('exit_*.json')];exits=[x for x in exits if x.get('model')=='cvae' and x['seed']==seed]
 intervals=[]
 for e in exits:
  start_ns=int(Path(e['log']).stem.rsplit('_',1)[1]);start=start_ns/1e9;end=datetime.datetime.fromisoformat(e['UTC'].replace('Z','+00:00')).timestamp();intervals.append(dict(start_UTC=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),end_UTC=e['UTC'],seconds=end-start,exit_status=e['exit_status']))
 active=sum(x['seconds'] for x in intervals);wall=datetime.datetime.fromisoformat(success['UTC'].replace('Z','+00:00')).timestamp()-min(datetime.datetime.fromisoformat(x['start_UTC']).timestamp() for x in intervals)
 means=[]
 for start in range(0,60000,1000):
  window=rows[start:start+1000];means.append(dict(update=start+1000,**{k:float(np.mean([x[k] for x in window])) for k in ['loss','coarse_cd','dense_cd','kl_nats','active_KL_dims','prior_std','posterior_std','end_to_end_seconds']}))
 curves[seed]=dict(training_windows=means,validation=val)
 audit.append(dict(seed=seed,completed_optimizer_updates=60000,pair_presentations=240000,all60000_updates_finite=True,consecutive_no_skips=True,checkpoint_updates=checkpoints,
   optimizer_RNG_and_cursor_metadata_present_all_checkpoints=True,selected_and_final_actual_state_hash_restores='See GPU_evaluation_complete.json',initial_model_hash=initial['model_sha256'],
   selected_update=best['checkpoint']['updates'],selected_model_hash=best['checkpoint']['model_sha256'],final_model_hash=final['model_sha256'],
   active_process_wall_seconds=active,start_to_success_wall_seconds=wall,interruption_gap_seconds=wall-active,process_intervals=intervals,
   training_loop_sum_seconds=sum(x['end_to_end_seconds'] for x in rows),last1000_training=means[-1],compiler_flags=c['xla_flags'],
   actual_full_run_peak_NVML_memory='Not retained; GPU accounting disabled. Do not substitute readiness measurement.',readiness_training_process_peak_GiB=2.689453125,
   compiled_peak_estimate_GiB=1.6492949174717069,unrecovered_failures=False,recovered_failure='Seed0 first-validation JSON bookkeeping failure' if seed==0 else None))
assert len({x['initial_model_hash'] for x in audit})==3
write(OUT/'training_audit.json',dict(status='PASS',seeds=audit,independent_initialization=True,training_curves=curves,latent_threshold_KL_nats=.01,posterior_mean_variance_threshold=.01))
print('TRAINING AUDIT COMPLETE',flush=True)

def score_clouds(clouds,label):
 rows=[]
 for i,(p,g,obj) in enumerate(zip(clouds,GT,ids)):
  value,pd,gd=metric(p,g);sp=shape(p);sg=shape(g);reg=regions[i]
  row=dict(object_id=obj,index=i,view=0,CD_L1=float(value),CD_L2=float(.5*(np.square(pd).mean()+np.square(gd).mean())),
   prediction_to_GT=float(pd.mean()),GT_to_prediction=float(gd.mean()),GT_coverage_002=float((gd<.02).mean()),GT_coverage_004=float((gd<.04).mean()),
   lower_body_coverage_002=float((gd[reg['lower']]<.02).mean()),lower_body_coverage_004=float((gd[reg['lower']]<.04).mean()),
   missing_region_coverage_002=float((gd[reg['missing']]<.02).mean()),missing_region_coverage_004=float((gd[reg['missing']]<.04).mean()),
   prediction_offsurface_fraction_002=float((pd>.02).mean()),prediction_offsurface_fraction_004=float((pd>.04).mean()),prediction_to_GT_p95=float(np.percentile(pd,95)),
   prediction_to_GT_p99=float(np.percentile(pd,99)),prediction_to_GT_max=float(pd.max()),GT_to_prediction_max=float(gd.max()),
   coordinate_min=float(p.min()),coordinate_max=float(p.max()),coordinate_abs_max=float(np.abs(p).max()),points_abs_coordinate_over1=int((np.abs(p)>1).any(1).sum()),
   **sp,**{f'GT_{k}':v for k,v in sg.items()})
  rows.append(row)
 print('SCORED',label,len(rows),np.mean([r['CD_L1'] for r in rows]),flush=True);return rows

metrics={};per={};latent_summaries=[]
for seed in range(3):
 out=OUT/f'seed{seed}';inf=read(out/'inference.json');pred=np.load(out/'prior_predictions.npy',mmap_mode='r');po=np.load(out/'posterior_diagnostic_predictions.npy',mmap_mode='r')
 rows=score_clouds(pred,f'PCN_CVAE_seed{seed}');posts=score_clouds(po,f'posterior_diagnostic_seed{seed}');stats=numeric_summary(rows);stats.update(seed=seed,selected_update=inf['checkpoint_updates'],
   mean_latency_ms=1000*np.mean(inf['per_car_latency_seconds']),median_latency_ms=1000*np.median(inf['per_car_latency_seconds']),p95_latency_ms=1000*np.percentile(inf['per_car_latency_seconds'],95),
   posterior_diagnostic_mean_CD_L1=float(np.mean([r['CD_L1'] for r in posts])),parameters=inf['parameters'])
 metrics[f'PCN_seed{seed}']=stats;per[f'PCN_seed{seed}']=rows;write(out/'per_car_metrics.json',rows);csv_save(out/'per_car_metrics.csv',rows);write(out/'summary_metrics.json',stats)
 latent=np.load(out/'latent_parameters.npz');kld=latent['KL'].mean(0);qvar=latent['posterior_mean'].var(0);pvar=latent['prior_mean'].var(0)
 samples=np.load(out/'eight_prior_samples.npy',mmap_mode='r');meanclouds=np.load(out/'prior_mean_predictions.npy',mmap_mode='r');lr=[];pairrows=[]
 for car,obj in enumerate(inf['latent_cohort_ids']):
  i=ids.index(obj);clouds=samples[car];shapes=np.array([[shape(p)[k] for k in ['length90','width90','height90','width_length_ratio','height_length_ratio']] for p in clouds])
  covers=[];missing=[];quality=[]
  for p in clouds:
   v,_,gd=metric(p,GT[i]);quality.append(v);covers.append((gd<.02).mean());missing.append((gd[regions[i]['missing']]<.02).mean())
  pairs=[];rms=[];first3=[];iou=[]
  voxels=[{tuple(x) for x in np.floor(np.asarray(p)/.02).astype(int)} for p in clouds]
  for a,b in itertools.combinations(range(8),2):
   v,_,_=metric(clouds[a],clouds[b]);pairs.append(v);rms.append(float(np.sqrt(np.square(clouds[a]-clouds[b]).mean())))
   vi=len(voxels[a]&voxels[b])/len(voxels[a]|voxels[b]);iou.append(vi)
   if b<3:first3.append(v)
   pairrows.append(dict(object_id=obj,draw_a=a,draw_b=b,pair_CD_L1=float(v),indexed_RMS=rms[-1],voxel_002_IoU=vi))
  mean_v,_,_=metric(meanclouds[car],GT[i])
  lr.append(dict(object_id=obj,mean_pair_CD_L1=float(np.mean(pairs)),first3_mean_pair_CD_L1=float(np.mean(first3)),indexed_RMS=float(np.mean(rms)),voxel_002_IoU=float(np.mean(iou)),
   sample_quality_mean=float(np.mean(quality)),sample_quality_SD=float(np.std(quality)),GT_coverage_002_SD=float(np.std(covers)),missing_coverage_002_SD=float(np.std(missing)),
   prior_mean_decode_CD_L1=float(mean_v),sample_shape_SD=shapes.std(0).tolist(),sample_shape_mean=shapes.mean(0).tolist()))
 latent_summary=dict(seed=seed,total_KL_nats=float(kld.sum()),mean_KL_per_dimension=kld.tolist(),active_KL_dimensions_gt001=int((kld>.01).sum()),
   posterior_mean_variance_per_dimension=qvar.tolist(),prior_mean_variance_per_dimension=pvar.tolist(),posterior_mean_variance_active_gt001=int((qvar>.01).sum()),
   prior_posterior_mean_gap_RMS=float(np.sqrt(np.square(latent['posterior_mean']-latent['prior_mean']).mean())),
   conditional_residual_qminus_p_variance=float(np.var(latent['posterior_mean']-latent['prior_mean'],axis=0).mean()),
   prior_std_mean=float(latent['prior_std'].mean()),posterior_std_mean=float(latent['posterior_std'].mean()),
   log_variance_clip_fraction=float(np.mean((2*np.log(latent['prior_std'])<=-7.999)|(2*np.log(latent['prior_std'])>=5.999))),
   mean_pair_CD_L1=float(np.mean([x['mean_pair_CD_L1'] for x in lr])),first3_mean_pair_CD_L1=float(np.mean([x['first3_mean_pair_CD_L1'] for x in lr])),
   mean_indexed_RMS=float(np.mean([x['indexed_RMS'] for x in lr])),mean_quality_SD=float(np.mean([x['sample_quality_SD'] for x in lr])),
   mean_voxel_IoU=float(np.mean([x['voxel_002_IoU'] for x in lr])),mean_shape_SD=np.mean([x['sample_shape_SD'] for x in lr],axis=0).tolist(),
   mean_missing_coverage_SD=float(np.mean([x['missing_coverage_002_SD'] for x in lr])),cohort=lr)
 latent_summaries.append(latent_summary);write(out/'latent_analysis.json',latent_summary);csv_save(out/'latent_pair_distances.csv',pairrows)
 print('LATENT ANALYSIS',seed,latent_summary['mean_pair_CD_L1'],latent_summary['mean_shape_SD'],flush=True)

# Recompute the separately retained final endpoint for seed0; seeds1/2 selected=final.
final0=np.load(RUN/'CIS5180_cvae_seed0/validation/update_00060000_seed_2026/predictions.npy',mmap_mode='r');finalrows=score_clouds(final0,'PCN_seed0_final60000');write(OUT/'seed0_final_endpoint_metrics.json',numeric_summary(finalrows));csv_save(OUT/'seed0_final_endpoint_per_car.csv',finalrows)

oldroot=ROOT/'runs/car_cvae_course_seed0_gpu2/evaluation_final';oldprotocol=read(oldroot/'protocol.json');assert oldprotocol['validation_ids']==ids and oldprotocol['view']==0 and oldprotocol['output_points']==oldprotocol['target_points']==16384 and not oldprotocol['best_of_k']
fmroot=ROOT/'runs/vanilla_matched_evaluation_20261104_162101_754937';fmprotocol=read(fmroot/'evaluation_protocol.json');assert fmprotocol['validation_ids']==ids and fmprotocol['view']==0 and fmprotocol['num_points']==16384 and fmprotocol['native_coordinates'] and fmprotocol['data_fingerprint']==data.fingerprint
fmrows=read(fmroot/'capacity/per_object_metrics.json');oldrows=read(oldroot/'seed_2026/per_object_metrics.json');assert [x['object_id'] for x in oldrows]==ids and [x['object_id'] for x in fmrows]==ids
historical_paths=dict(Historical_CVAE=oldroot/'seed_2026/predictions.npy',Vanilla_FM=fmroot/'capacity/evaluation/validation_predictions.npy')
historical_protocol=dict(compatible_geometry_and_metric=True,validation_ids_identical=True,view=0,native_coordinates=True,output_points=16384,GT_points=16384,no_best_of_K=True,
 noise_policy_caveat='Historical object_hash_v1 hashes compactJSON[base_seed,val,object,view] to a JAX key; new protocol hashesobject|view thenfold_in. Both fixed one-draw policies; not identical random realizations.',
 old_CVAE_protocol=oldprotocol,historical_FM_protocol=fmprotocol,paths={k:str(v) for k,v in historical_paths.items()})
for label,path in historical_paths.items():
 clouds=np.load(path,mmap_mode='r');assert clouds.shape==(100,16384,3);rows=score_clouds(clouds,label)
 saved=oldrows if label=='Historical_CVAE' else fmrows
 assert max(abs(row['CD_L1']-s['chamfer_l1']) for row,s in zip(rows,saved))<1e-12
 per[label]=rows;metrics[label]=numeric_summary(rows);csv_save(OUT/f'{label}_per_car.csv',rows);historical_protocol[label+'_prediction_SHA256']=digest(path)
write(OUT/'historical_protocol_verification.json',historical_protocol)
oldclouds=[np.load(oldroot/f'seed_{s}/predictions.npy',mmap_mode='r') for s in [2026,2027,2028]]
cohort_ids=read(OUT/'seed0/inference.json')['latent_cohort_ids'];oldpairs=[]
for obj in cohort_ids:
 i=ids.index(obj)
 for a,b in itertools.combinations(range(3),2):
  v,_,_=metric(oldclouds[a][i],oldclouds[b][i]);oldpairs.append(dict(object_id=obj,a=a,b=b,pair_CD_L1=float(v)))
write(OUT/'historical_CVAE_latent_comparison.json',dict(mean_three_draw_pair_CD_L1=float(np.mean([x['pair_CD_L1'] for x in oldpairs])),pairs=oldpairs,comparison='Same8 objects and first3 draws for each model; historical has one training seed and a different deterministic key hash algorithm'))

across={k:dict(mean=float(np.mean([metrics[f'PCN_seed{s}'][k] for s in range(3)])),sample_SD=float(np.std([metrics[f'PCN_seed{s}'][k] for s in range(3)],ddof=1))) for k in ['CD_L1','median_CD_L1','CD_L2','prediction_to_GT','GT_to_prediction','GT_coverage_002','GT_coverage_004','lower_body_coverage_002','lower_body_coverage_004','missing_region_coverage_002','missing_region_coverage_004','prediction_offsurface_fraction_002']}
average_car=np.mean([[r['CD_L1'] for r in per[f'PCN_seed{s}']] for s in range(3)],axis=0)
comparisons={label:bootstrap(average_car-np.array([r['CD_L1'] for r in per[label]])) for label in historical_paths}
for label in historical_paths:comparisons[label]['mean_relative_CD_reduction']=1-across['CD_L1']['mean']/metrics[label]['CD_L1']
variations={}
for label,rows in per.items():
 a=np.array([[r[k] for k in ['length90','width90','height90','width_length_ratio','height_length_ratio']] for r in rows]);g=np.array([[r['GT_'+k] for k in ['length90','width90','height90','width_length_ratio','height_length_ratio']] for r in rows])
 variations[label]=dict(shape_feature_order=['length90','width90','height90','width/length','height/length'],pred_SD=a.std(0).tolist(),GT_SD=g.std(0).tolist(),SD_ratio=(a.std(0)/g.std(0)).tolist(),
  predicted_GT_Pearson=[float(np.corrcoef(a[:,j],g[:,j])[0,1]) for j in range(5)],shape_MAE=np.abs(a-g).mean(0).tolist())
gt_between=[];pred_between={label:[] for label in ['PCN_seed0','PCN_seed1','PCN_seed2','Historical_CVAE','Vanilla_FM']}
cohort_ix=[ids.index(x) for x in cohort_ids]
arrays={f'PCN_seed{s}':np.load(OUT/f'seed{s}/prior_predictions.npy',mmap_mode='r') for s in range(3)};arrays.update({k:np.load(v,mmap_mode='r') for k,v in historical_paths.items()})
for a,b in itertools.combinations(cohort_ix,2):
 gt_between.append(metric(GT[a],GT[b])[0])
 for label,clouds in arrays.items():pred_between[label].append(metric(clouds[a],clouds[b])[0])
write(OUT/'shape_variation.json',dict(across100=variations,between8_cohort_GT_mean_CD_L1=float(np.mean(gt_between)),between8_cohort_model_mean_CD_L1={k:float(np.mean(v)) for k,v in pred_between.items()}))

selection=[dict(object_id=obj,index=ids.index(obj),reason='Prespecified unchanged8-object E6 cohort, selected before current scores; includes ordinary/wheel examples, tall large-wheel vehicle and elongated truck') for obj in cohort_ids]
for index,reason in [(int(np.argmin(average_car)),'Best mean per-carCD across3 trained seeds; explicitly score-selected'),(int(np.argmax(average_car)),'Worst mean per-carCD across3 trained seeds; explicitly score-selected'),(int(np.argsort(average_car)[len(ids)//2]),'Median mean per-carCD across3 trained seeds; explicitly score-selected')]:
 if ids[index] not in [x['object_id'] for x in selection]:selection.append(dict(object_id=ids[index],index=index,reason=reason))
for x in selection:x['mean_across_seed_CD_L1']=float(average_car[x['index']])
write(OUT/'selection.json',selection);csv_save(OUT/'selection.csv',selection)
write(OUT/'metrics_summary.json',dict(selected_checkpoint_metrics=metrics,across_three_independent_training_seeds=across,
    best_seed=int(np.argmin([metrics[f'PCN_seed{s}']['CD_L1'] for s in range(3)])),worst_seed=int(np.argmax([metrics[f'PCN_seed{s}']['CD_L1'] for s in range(3)])),
    paired_comparisons=comparisons,latent_summaries=latent_summaries))
print('CPU ANALYSIS COMPLETE',across['CD_L1'],flush=True)
