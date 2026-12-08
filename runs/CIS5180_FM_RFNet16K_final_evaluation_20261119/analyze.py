"""Canonical fullGT16K analysis, paired uncertainty, and team-compatible exports."""
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.spatial import cKDTree
from common import ROOT,OUT,RUN,OLD,read,write,digest,csv_write
from data_processing import PointCloudDataset
from src.flow3d.evaluation.metrics import chamfer_distance
from team_completion.artifacts import export_prediction,load_prediction
from team_completion.evaluation import evaluate
assert read(OUT/'GPU_inference_complete.json')['status']=='PASS'
data=PointCloudDataset(ROOT/'data/pcn/processed/cars_official_v1',splits=('val',),verify=True)
ids=list(data.val_ids);GT=np.asarray(data.points['val']);partial=[data.example('val',obj,view=0).observation for obj in ids]
oldprotocol=read(OLD/'historical_protocol_verification.json')
arrays=dict(Historical_Vanilla_FM=np.load(oldprotocol['paths']['Vanilla_FM'],mmap_mode='r'),
 PCN_CVAE_seed0=np.load(OLD/'seed0/prior_predictions.npy',mmap_mode='r'),
 FM_RFNet=np.load(OUT/'rfnet_actual_B1.npy',mmap_mode='r'),
 FM_coarse2048=np.load(OUT/'coarse_B1.npy',mmap_mode='r'),
 RFNet_scheduled_cache=np.load(RUN/'CIS5180_rfnet_seed0/validation/update_00120000_seed_2026/predictions.npy',mmap_mode='r'))
regions=[]
for p,g in zip(partial,GT):regions.append(dict(lower=g[:,1]<=np.quantile(g[:,1],.25),missing=cKDTree(p).query(g,workers=1)[0]>.03))
def shape(p):
 span=np.percentile(p,95,axis=0)-np.percentile(p,5,axis=0)
 return dict(length90=float(max(span[0],span[2])),width90=float(min(span[0],span[2])),height90=float(span[1]))
def score(clouds,label):
 rows=[]
 for i,(obj,p,g) in enumerate(zip(ids,clouds,GT)):
  assert p.shape==(2048 if label=='FM_coarse2048' else 16384,3) and p.dtype==np.float32 and np.isfinite(p).all()
  pd=cKDTree(g.astype(float)).query(p.astype(float),workers=1)[0];gd=cKDTree(p.astype(float)).query(g.astype(float),workers=1)[0]
  canonical=chamfer_distance(p,g)
  assert abs(canonical['chamfer_l1']-.5*(pd.mean()+gd.mean()))<1e-15
  row=dict(model=label,training_seed=0,inference_seed=2026,object_id=obj,index=i,view=0,output_points=len(p),
   CD_L1=canonical['chamfer_l1'],CD_L2=canonical['chamfer_l2'],prediction_to_GT=canonical['prediction_to_target'],GT_to_prediction=canonical['target_to_prediction'])
  for t,suffix in [(.02,'002'),(.04,'004')]:
   row.update({f'GT_coverage_{suffix}':float((gd<t).mean()),f'missing_region_coverage_{suffix}':float((gd[regions[i]["missing"]]<t).mean()),
    f'lower_body_coverage_{suffix}':float((gd[regions[i]["lower"]]<t).mean()),f'off_surface_{suffix}':float((pd>t).mean())})
  nn=cKDTree(p).query(p,k=2,workers=1)[0][:,1]
  row.update(prediction_to_GT_max=float(pd.max()),GT_to_prediction_max=float(gd.max()),
   prediction_to_GT_p99=float(np.percentile(pd,99)),coordinate_min=float(p.min()),coordinate_max=float(p.max()),
   points_abs_coordinate_over1=int((np.abs(p)>1).any(-1).sum()),NN_spacing_mean=float(nn.mean()),NN_spacing_CV=float(nn.std()/nn.mean()),
   **shape(p),**{'GT_'+k:v for k,v in shape(g).items()})
  rows.append(row)
 return rows
rows={};summary={}
for label,clouds in arrays.items():
 rs=score(clouds,label);rows[label]=rs
 fields=[k for k,v in rs[0].items() if isinstance(v,(int,float)) and k not in ['training_seed','inference_seed','view','index','output_points']]
 s={k:float(np.mean([r[k] for r in rs])) for k in fields}
 s.update(n_objects=100,output_points=clouds.shape[1],median_CD_L1=float(np.median([r['CD_L1'] for r in rs])),SD_CD_L1=float(np.std([r['CD_L1'] for r in rs],ddof=1)),
  global_coordinate_min=float(clouds.min()),global_coordinate_max=float(clouds.max()),max_prediction_to_GT=max(r['prediction_to_GT_max'] for r in rs),
  max_GT_to_prediction=max(r['GT_to_prediction_max'] for r in rs),points_abs_coordinate_over1=sum(r['points_abs_coordinate_over1'] for r in rs),
  proportion_correlation={k:float(np.corrcoef([r[k] for r in rs],[r['GT_'+k] for r in rs])[0,1]) for k in ['length90','width90','height90']},
  predicted_to_GT_proportion_SD_ratio={k:float(np.std([r[k] for r in rs],ddof=1)/np.std([r['GT_'+k] for r in rs],ddof=1)) for k in ['length90','width90','height90']})
 summary[label]=s;write(OUT/f'{label}_per_car.json',rs);csv_write(OUT/f'{label}_per_car.csv',rs)
 print('SCORED',label,s['CD_L1'],s['CD_L2'],flush=True)
assert abs(summary['Historical_Vanilla_FM']['CD_L1']-.012795349548196049)<1e-12
assert abs(summary['PCN_CVAE_seed0']['CD_L1']-.009890419957162)<1e-12
assert abs(summary['RFNet_scheduled_cache']['CD_L1']-read(RUN/'CIS5180_rfnet_seed0/best.json')['validation']['mean_CD_L1'])<1e-12
# Reproduce every prior saved per-car score, not only its aggregate.
for label,path in [('Historical_Vanilla_FM',OLD/'Vanilla_FM_per_car.csv'),('PCN_CVAE_seed0',OLD/'seed0/per_car_metrics.json')]:
 if path.suffix=='.csv':
  import csv
  expected=list(csv.DictReader(path.open()))
 else:expected=read(path)
 for a,b in zip(rows[label],expected):assert a['object_id']==b['object_id'] and abs(a['CD_L1']-float(b['CD_L1']))<1e-12

def bootstrap(delta):
 x=np.asarray(delta,float);rng=np.random.default_rng(5180);v=x[rng.integers(0,len(x),(20000,len(x)))].mean(1)
 return dict(mean_delta=float(x.mean()),median_delta=float(np.median(x)),fraction_new_better=float((x<0).mean()),fraction_reference_better=float((x>0).mean()),
  mean_delta_95CI=np.percentile(v,[2.5,97.5]).tolist(),unit='paired objects conditional on fixed checkpoints; not independent model training replications')
paired_rows=[];comparisons={}
for reference in ['Historical_Vanilla_FM','PCN_CVAE_seed0','FM_coarse2048','RFNet_scheduled_cache']:
 delta=[n['CD_L1']-o['CD_L1'] for n,o in zip(rows['FM_RFNet'],rows[reference])]
 comparisons['FM_RFNet_minus_'+reference]=bootstrap(delta)
for i,obj in enumerate(ids):
 paired_rows.append(dict(object_id=obj,view=0,**{label:r[i]['CD_L1'] for label,r in rows.items()},
  RF_minus_CVAE=rows['FM_RFNet'][i]['CD_L1']-rows['PCN_CVAE_seed0'][i]['CD_L1'],
  RF_minus_historical=rows['FM_RFNet'][i]['CD_L1']-rows['Historical_Vanilla_FM'][i]['CD_L1'],
  refinement_delta=rows['FM_RFNet'][i]['CD_L1']-rows['FM_coarse2048'][i]['CD_L1']))
csv_write(OUT/'paired_per_car.csv',paired_rows);write(OUT/'paired_comparisons.json',comparisons)
# Recover exact original four IDs; predeclare every score-selected role explicitly.
selection=read(OUT/'visual_selection_before_scoring.json');selected=[dict(x,role='historical representative') for x in selection['representative_four']]
new_scores=np.array([r['CD_L1'] for r in rows['FM_RFNet']]);order=np.argsort(new_scores);delta=np.array([r['RF_minus_CVAE'] for r in paired_rows])
roles=[(int(order[0]),'score-selected best RF'),(int(order[50]),'score-selected median RF'),(int(order[-1]),'score-selected worst RF'),
 (int(delta.argmin()),'score-selected largest RF improvement vs CVAE'),(int(delta.argmax()),'score-selected largest RF deterioration vs CVAE')]
for i,role in roles:selected.append(dict(index=i,object_id=ids[i],role=role,reason=role,RF_CD_L1=float(new_scores[i]),RF_minus_CVAE=float(delta[i])))
write(OUT/'visualization_selection.json',selected);csv_write(OUT/'visualization_selection.csv',selected)
# Shared v1 export for all three deployable 16K methods; no invented model family.
gpu=read(OUT/'GPU_inference_complete.json')
identity=dict(Stage1=read(RUN/'CIS5180_fm_seed0/best.json')['checkpoint'],Stage2=gpu['checkpoint'])
write(OUT/'pipeline_identity.json',identity)
pipeline_checkpoint=dict(id='fm050000_rf120000_seed0',sha256=digest(OUT/'pipeline_identity.json'))
cp_cv=read(RUN/'CIS5180_cvae_seed0/best.json')['checkpoint']
provenance=read(ROOT/'runs/vanilla_matched_evaluation_20261104_162101_754937/capacity/provenance.json')
contracts=[('Historical_Vanilla_FM','historical_vanilla_fm16k',dict(id='vanilla_fm_seed0_u060000',sha256=provenance['checkpoint_sha256'])),
 ('PCN_CVAE_seed0','pcn_cvae16k',dict(id='pcn_cvae16k_seed0_u050000',sha256=cp_cv['model_sha256'])),
 ('FM_RFNet','fm_rfnet16k',pipeline_checkpoint)]
exportroot=OUT/'predictions'
if not (OUT/'prediction_export_COMPLETE.json').exists():
 assert not exportroot.exists(),'Partial export root needs separate diagnosis; never overwrite'
 for label,name,checkpoint in contracts:
  for i,obj in enumerate(ids):
   path=export_prediction(exportroot,arrays[label][i],model_name=name,model_version='final_comparison_v1',training_seed=0,inference_seed=2026,object_id=obj,
    checkpoint=checkpoint,reproducibility=dict(noise_policy='object_hash_v1' if label=='Historical_Vanilla_FM' else 'SHA256(object|view0) thenfold_in',
     base_seed=2026,source_checkpoint_pair='pipeline_identity.json' if label=='FM_RFNet' else None,
     Stage1_model_sha256=identity['Stage1']['model_sha256'] if label=='FM_RFNet' else None,
     Stage2_model_sha256=identity['Stage2']['model_sha256'] if label=='FM_RFNet' else None,actual_inference_batch=1))
   xyz,meta=load_prediction(path);assert np.array_equal(xyz,arrays[label][i])
 evaluate(exportroot,data.path,OUT/'shared_evaluator_replay')
 write(OUT/'prediction_export_COMPLETE.json',dict(n_models=3,objects_per_model=100,canonical_v1_roundtrip_and_shared_evaluation=True))
parameters=gpu['parameters'];active=parameters['Stage1']['inference_active']+parameters['RFNet']['inference_active']
summary['FM_RFNet'].update(parameters_active=active,parameters_registered=parameters['Stage1'].get('total_registered',parameters['Stage1']['total_trainable'])+parameters['RFNet']['total_trainable'],
 mean_inference_seconds=read(OUT/'pipeline_timing.json')['mean']['full_API_including_output_transfer_seconds'])
summary['PCN_CVAE_seed0'].update(parameters_trainable=8633603,parameters_inference=7254659,mean_inference_seconds=read(OUT/'CVAE_latency.json')['mean_seconds'])
summary['Historical_Vanilla_FM'].update(parameters_trainable=880323,parameters_inference=880323,mean_inference_seconds=read(OUT/'historical_FM_latency.json')['mean_seconds'])
summary['PCN_CVAE_three_training_seed_aggregate']=read(OLD/'metrics_summary.json')['across_three_independent_training_seeds']
write(OUT/'summary.json',dict(models=summary,paired=comparisons,selected_checkpoint_update=120000,final_checkpoint_update=120000,
 selected_and_final_identical=True,cache_equivalence=read(OUT/'cache_and_batch_equivalence.json'),
 refinement=dict(before='FM_coarse2048',after='FM_RFNet',reference='same fullGT16K',output_density_confound=True,
 improvements=int(sum(r['refinement_delta']<0 for r in paired_rows)),damaged_cars=int(sum(r['refinement_delta']>0 for r in paired_rows))),
 shape_variation_caveat='Across100 conditional shapes, one fixed draw each; not within-object semantic multimodality.',
 no_training=True,no_official_test=True,development_validation_not_untouched_test=True))
print('ALL_CANONICAL_METRICS_AND_EXPORTS_COMPLETE',flush=True)
