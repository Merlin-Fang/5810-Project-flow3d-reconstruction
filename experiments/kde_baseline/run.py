"""Full frozen100-car KDE export/evaluation. CPU only; no neural imports/training.

Prediction runs in a fresh process with input-only artifacts and a fail-closed
file-access guard against every prepared data/GT file. Scoring occurs later.
"""
import argparse,csv,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
from baselines.kde import ObservationGaussianKDE,POLICY,VERSION
from team_completion.adapters import ObservationCompletionAdapter
from team_completion.artifacts import development_manifest,stable_object_seed,export_prediction,load_prediction,digest,json_write
ROOT=Path(__file__).resolve().parents[2]

def write(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);json_write(p,data)

def csv_write(path,rows):
 with Path(path).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare(data,out):
 from team_completion.evaluation import load_development_data
 ds=load_development_data(data);ids=list(ds.val_ids);observed=[]
 for obj in ids:
  example=ds.example('val',obj,view=0);observed.append(example.observation.copy())
 assert ids==development_manifest()['object_ids'] and len(ids)==100
 padded=np.zeros((100,2048,3),np.float32);mask=np.zeros((100,2048),bool)
 for i,p in enumerate(observed):padded[i,:len(p)]=p;mask[i,:len(p)]=True
 with (out/'inputs_without_GT.npz').open('xb') as f:np.savez(f,partial=padded,mask=mask,object_ids=np.array(ids))
 write(out/'config.json',dict(model='kde',model_version=VERSION,training_seed=None,base_inference_seed=2026,
  data_path=str(data),cohort_manifest=str(ROOT/'team_completion/data/pcn_cars_development_v1.json'),cohort_sha256=digest(ROOT/'team_completion/data/pcn_cars_development_v1.json'),
  input_sha256=digest(out/'inputs_without_GT.npz'),policy=POLICY,source_sha256={n:digest(ROOT/n) for n in ['baselines/kde.py','experiments/kde_baseline/run.py','team_completion/adapters.py','team_completion/artifacts.py','team_completion/evaluation.py','src/flow3d/evaluation/metrics.py']},
  object_seed_policy='object_hash_v1: first4 SHA256 bytes of compact JSON[2026,"val",canonical_object_id,0], little-endian uint32; shared stable_object_seed',
  metric='16384 prediction vs fullGT16384, canonical CD-L1/CD-L2, all100 cars, one draw, native coordinates; no best-of-K/GT alignment',
  bandwidth_selection='Scott policy fixed from handoff before computing any validation metric; no tuning',
  method_reference='https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.stats.gaussian_kde.html',
  created_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 print('INPUTS_PREPARED',100,'GT not exported',flush=True)

def predict(out):
 cfg=json.loads((out/'config.json').read_text());data_path=Path(cfg['data_path']).resolve();forbidden=[]
 # Installed NumPy/SciPy modules are imported before the prediction-only guard.
 def guard(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).absolute()
   if p==data_path or p.is_relative_to(data_path) or p.is_relative_to(ROOT/'data'):
    forbidden.append(str(p));raise PermissionError('No dataset/GT access during KDE prediction: '+str(p))
 sys.addaudithook(guard)
 with np.load(out/'inputs_without_GT.npz',allow_pickle=False) as f:partials=f['partial'];masks=f['mask'];ids=f['object_ids'].tolist()
 assert digest(out/'inputs_without_GT.npz')==cfg['input_sha256'] and ids==development_manifest()['object_ids']
 kde=ObservationGaussianKDE();adapter=ObservationCompletionAdapter(kde);clouds=[];timings=[];records=[];start=time.perf_counter()
 for i,obj in enumerate(ids):
  seed=stable_object_seed(2026,obj,0);xyz=adapter.complete(partials[i],masks[i],seed=seed);meta=dict(kde.last_metadata)
  # Fresh same-seed replay checks output geometry, never selects a better draw.
  np.testing.assert_array_equal(xyz,adapter.complete(partials[i],masks[i],seed=seed))
  record=export_prediction(out/'predictions',xyz,model_name='kde',model_version=VERSION,training_seed=None,inference_seed=2026,object_id=obj,view=0,
   reproducibility=dict(base_seed=2026,object_seed_policy=cfg['object_seed_policy'],**meta))
  loaded,m=load_prediction(record);np.testing.assert_array_equal(loaded,xyz)
  assert m['model']['training_seed'] is None and m['inference']['reproducibility']['GT_used'] is False
  clouds.append(xyz);timings.append(dict(object_id=obj,index=i,**meta));records.append(str(record))
  if i%10==0:print('KDE_PREDICT',i+1,100,'ridge',meta['ridge_variance'],flush=True)
 with (out/'predictions.npy').open('xb') as f:np.save(f,np.array(clouds))
 assert not forbidden and not any(n in sys.modules for n in ['jax','flax','torch'])
 write(out/'prediction_receipt.json',dict(status='COMPLETE',n_objects=100,output_shape=[100,16384,3],dtype='float32',all100_same_seed_replay_bitwise=True,all100_export_reload_bitwise=True,
  no_GT_file_access_guard=True,forbidden_file_attempts=forbidden,no_ML_framework_import=True,records=records,per_object_sampling=timings,
  regularization_count=sum(r['regularized'] for r in timings),failures=[],prediction_export_replay_wall_seconds=time.perf_counter()-start,
  CPU=platform.processor(),machine=platform.machine(),python=sys.version,threads=dict(OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'))))
 print('ALL100_KDE_PREDICTIONS_COMPLETE',flush=True)

def score(data,out):
 from scipy.spatial import cKDTree
 from team_completion.evaluation import evaluate,load_development_data
 shared=evaluate(out/'predictions',data,out/'shared_evaluation',require_full=True);assert shared[0]['n_objects']==100
 rows=json.loads((out/'shared_evaluation/per_object.json').read_text());ds=load_development_data(data)
 clouds=np.load(out/'predictions.npy',mmap_mode='r');receipt=json.loads((out/'prediction_receipt.json').read_text());results=[]
 for i,(obj,r,t) in enumerate(zip(ds.val_ids,rows,receipt['per_object_sampling'])):
  assert r['object_id']==obj==t['object_id'];gt=ds.ground_truth('val',obj);obs=ds.example('val',obj,view=0).observation
  dist=cKDTree(clouds[i]).query(gt,workers=1)[0];missing=cKDTree(obs).query(gt,workers=1)[0]>.03;lower=gt[:,1]<=np.percentile(gt[:,1],25)
  coverage={}
  for threshold,suffix in [(.02,'002'),(.04,'004')]:
   for name,subset in [('GT_coverage_',np.ones(len(gt),bool)),('missing_region_coverage_',missing),('lower_body_coverage_',lower)]:
    coverage[name+suffix]=float(np.mean(dist[subset]<threshold)) if subset.any() else None
  results.append(dict(index=i,**r,**coverage,n_observed=len(obs),n_missing_GT=int(missing.sum()),n_lower_GT=int(lower.sum()),regularized=t['regularized'],ridge_variance=t['ridge_variance'],scott_factor=t['scott_factor'],derived_seed=t['derived_seed'],fit_seconds=t['fit_seconds'],sample_seconds=t['sample_seconds'],fit_and_sample_seconds=t['fit_and_sample_seconds']))
 fields=['chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction','GT_coverage_002','GT_coverage_004','missing_region_coverage_002','missing_region_coverage_004','lower_body_coverage_002','lower_body_coverage_004','fit_seconds','sample_seconds','fit_and_sample_seconds']
 summary=dict(n_objects=100,inference_seed=2026,training_seed=None,output_points=16384,reference_points=16384,
  **{k:float(np.mean([r[k] for r in results if r[k] is not None])) for k in fields},median_CD_L1=float(np.median([r['chamfer_l1'] for r in results])),per_car_sample_SD_CD_L1=float(np.std([r['chamfer_l1'] for r in results],ddof=1)),
  total_fit_and_sample_seconds=float(sum(r['fit_and_sample_seconds'] for r in results)),regularization_count=sum(r['regularized'] for r in results),numerical_failures=receipt['failures'],all100_same_seed_replay_bitwise=True,
  protocol=cfg_metric(out),coverage_policy='GT NN to prediction <.02/.04; missing GT >.03 from partial; lower GT Y<=25th percentile; equal car weights, no GT in inference')
 assert all(abs(summary[k]-shared[0][k])<1e-15 for k in ['chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction'])
 write(out/'per_car_metrics.json',results);csv_write(out/'per_car_metrics.csv',results);write(out/'summary.json',summary)
 write(out/'SUCCESS.json',dict(UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),n_objects=100,shared_evaluator_full_cohort=True,regularization_count=summary['regularization_count'],numerical_failures=[]))
 print('KDE100_COMPLETE',json.dumps(summary),flush=True)

def cfg_metric(out):return json.loads((out/'config.json').read_text())['metric']

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data/pcn/processed/cars_official_v1');p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['all','predict'],default='all');args=p.parse_args()
 out=args.out.resolve();data=args.data.resolve();out.mkdir(parents=True,exist_ok=True)
 if args.stage=='predict':predict(out);return
 if (out/'config.json').exists():raise FileExistsError('Use a fresh output directory; completed/partial artifacts are never overwritten')
 prepare(data,out)
 command=[sys.executable,'-m','experiments.kde_baseline.run','--out',str(out),'--stage','predict']
 write(out/'prediction_command.json',dict(command=command,scope='CPU-only prediction in fresh GT-guarded process'))
 with (out/'inference.log').open('x') as f:subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 score(data,out)

if __name__=='__main__':main()
