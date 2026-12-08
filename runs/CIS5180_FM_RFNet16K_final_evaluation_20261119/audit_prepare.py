"""CPU-only completion/provenance audit and preparation of GT-free inference inputs."""
import sys,os,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from common import ROOT,OUT,RUN,OLD,read,write,digest,csv_write
from data_processing import PointCloudDataset
from team_completion.artifacts import development_manifest
start=time.monotonic()
assert read(RUN/'fm_rfnet/SUCCESS.json') and read(RUN/'fm_rfnet/status.json')['state']=='COMPLETE'
protection={}
for parent in [RUN/'CIS5180_rfnet_seed0',RUN/'CIS5180_fm_seed0',*[RUN/f'CIS5180_cvae_seed{s}' for s in range(3)],
 ROOT/'runs/car_fm_capacity_baseline_20261011_174741_628752/checkpoints/best/60000',ROOT/'runs/CIS5180_CVAE_ablations_20261119']:
 for p in parent.rglob('*'):
  if p.is_file():
   st=p.stat();protection[str(p.relative_to(ROOT))]=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)
write(OUT/'preservation_before.json',protection)
audits={};trajectories={}
for kind,horizon,batch in [('fm',60000,32),('rfnet',120000,4)]:
 run=RUN/f'CIS5180_{kind}_seed0';config=read(run/'config.json');success=read(run/'SUCCESS.json');final=read(run/'final.json');best=read(run/'best.json')
 assert success['completed_updates']==horizon and final['updates']==horizon and final['presentations']==horizon*batch
 assert config['horizon']==horizon and config['batch_size']==batch and config['seed']==0
 assert not success['early_stopping'] and success['best_checkpoint']==best['checkpoint']['path']
 for name,sha in config['source_hashes'].items():assert digest(ROOT/name)==sha,name
 checkpoints=[];incomplete=[]
 for p in sorted((run/'checkpoints').glob('update_*')):
  if not (p/'receipt.json').is_file() or not (p/'state/_CHECKPOINT_METADATA').is_file():incomplete.append(str(p));continue
  receipt=read(p/'receipt.json');meta=read(p/'state/_CHECKPOINT_METADATA');tree=read(p/'state/_METADATA')['tree_metadata'];keys=' '.join(tree)
  assert meta['commit_timestamp_nsecs']>=meta['init_timestamp_nsecs']
  assert receipt['config_sha256']==digest(run/'config.json') and receipt['cursor']['data_fingerprint']=='18f4b8f5821fc261a25bf7b947860a2e0a5aecc324bf2da6ae851c063a61b583'
  assert all(x in keys for x in ['model','optimizer','key','updates','presentations','mu','nu'])
  assert (p/'state/manifest.ocdbt').is_file()
  checkpoints.append(receipt['updates'])
 assert not incomplete and checkpoints==sorted(set(range(0,horizon+1,1000))|set(config['validation_updates']))
 rows=[]
 for log in sorted(run.glob('metrics_attempt*.jsonl')):
  with log.open() as f:
   for line in f:rows.append(json.loads(line))
 bystep={r['step']:r for r in rows};assert sorted(bystep)==list(range(1,horizon+1)) and len(rows)==horizon
 assert all(r['finite'] and np.isfinite(r['loss']) and np.isfinite(r['gradient_norm']) and r['pairs']==r['step']*batch for r in rows)
 vals=[]
 for p in sorted((run/'validation').glob('*_seed_2026/summary.json')):
  s=read(p);step=s['updates'];assert s['n_objects']==100 and s['seed']==2026
  assert s['reference_points']==(2048 if kind=='fm' else 16384) and s['output_points']==s['reference_points']
  window=[bystep[i] for i in range(step-99,step+1)]
  vals.append(dict(update=step,train_loss=float(np.mean([r['loss'] for r in window])),train_loss_at_update=bystep[step]['loss'],
   CD_L1=s['mean_CD_L1'],CD_L2=s['mean_CD_L2'],P_to_GT=s['prediction_to_target'],GT_to_P=s['target_to_prediction'],
   wall_seconds=s['wall_seconds'],summary=str(p)))
 winner=min(vals,key=lambda s:(s['CD_L1'],s['update']));assert winner['update']==best['checkpoint']['updates']
 for i,v in enumerate(vals):
  v['best_so_far']=v['CD_L1']==min(x['CD_L1'] for x in vals[:i+1]);v['improvement_percent']=None if i==0 else 100*(vals[i-1]['CD_L1']-v['CD_L1'])/vals[i-1]['CD_L1']
 curves=[]
 for i in range(0,horizon,100):
  w=rows[i:i+100];curves.append(dict(update=i+len(w),mean_loss=float(np.mean([x['loss'] for x in w])),min_loss=min(x['loss'] for x in w),max_loss=max(x['loss'] for x in w)))
 # Preserve all raw points without smoothing for the publication training plot.
 np.savez_compressed(OUT/f'{kind}_training_curve_raw.npz',update=np.array([r['step'] for r in rows]),loss=np.array([r['loss'] for r in rows]))
 trajectories[kind]=dict(validation=vals,block100=curves)
 audits[kind]=dict(completed_updates=horizon,presentations=horizon*batch,consecutive_finite_records=len(rows),complete_checkpoints=len(checkpoints),
  final=final,best=best,config_sha256=digest(run/'config.json'),initialization=read(run/'initialization.json'),
  recorded_step_wall_seconds=float(sum(r['end_to_end_seconds'] for r in rows)),incomplete_checkpoints=incomplete)
 csv_write(OUT/f'{kind}_validation_trajectory.csv',vals)
 print('AUDIT',kind,horizon,'PASS',flush=True)
train=read(RUN/'coarse_seed0/manifest.json');val=read(RUN/'validation_coarse_seed0/manifest.json')
assert train['trials']==2 and train['distinct_pairs']==45416 and len(train['pairs'])==90832
assert train['pairs'][:45416]==train['pairs'][45416:] and len({tuple(x) for x in train['pairs'][:45416]})==45416
assert not train['oracle_GT_used_by_generator'] and train['sampling']==val['sampling']=='Euler50'
assert train['stage1_model_sha256']==val['stage1_model_sha256']==audits['fm']['best']['checkpoint']['model_sha256']
assert train['stage1_updates']==50000 and train['stage1_checkpoint']==audits['fm']['best']['checkpoint']['path']
assert digest(Path(train['stage1_checkpoint'])/'receipt.json')==train['stage1_receipt_sha256']
assert digest(RUN/'coarse_seed0/manifest.json')==audits['rfnet']['final']['cursor']['source_cache_sha256']
for name,manifest in [('coarse_seed0',train),('validation_coarse_seed0',val)]:
 array=RUN/name/'coarse.npy';assert digest(array)==manifest['coarse_sha256']
 clouds=np.load(array,mmap_mode='r');assert clouds.shape==(len(manifest['pairs']),2048,3)
 for batch,sha in enumerate(manifest['batch_checksums']):
  assert __import__('hashlib').sha256(np.asarray(clouds[batch*32:min((batch+1)*32,len(clouds))]).tobytes()).hexdigest()==sha
 print('CACHE',name,'all chunk hashes PASS',flush=True)
data=PointCloudDataset(ROOT/'data/pcn/processed/cars_official_v1',splits=('val',),verify=True)
ids=list(data.val_ids);assert ids==development_manifest()['object_ids']==val['ids']==read(OLD/'protocol.json')['validation_ids']
for file,sha in development_manifest()['prepared_geometry_sha256'].items():assert digest(data.path/file)==sha
shared=ROOT/'runs/vanilla_matched_evaluation_20261104_162101_754937/shared_inputs'
partial=np.zeros((100,2048,3),np.float32);mask=np.zeros((100,2048),bool)
for i,obj in enumerate(ids):
 ex=data.example('val',obj,view=0);obs=ex.observation;n=len(obs);partial[i,:n]=obs;mask[i,:n]=True
 oldobs=np.load(shared/(obj.split('/')[-1]+'_partial.npy'));assert np.array_equal(oldobs,obs)
 assert __import__('hashlib').sha256(ex.target.tobytes()).hexdigest()==read(shared/(obj.split('/')[-1]+'.json'))['gt_xyz_sha256']
np.savez(OUT/'inference_inputs_no_GT.npz',partial=partial,mask=mask,object_ids=np.array(ids))
historical=read(OLD/'historical_protocol_verification.json');oldfm=Path(historical['paths']['Vanilla_FM'])
assert digest(oldfm)==historical['Vanilla_FM_prediction_SHA256']
assert read(oldfm.parent/'validation_ids.json')==ids
provenance=read(oldfm.parents[1]/'provenance.json');h=__import__('hashlib').sha256()
for p in sorted(Path(provenance['checkpoint']).rglob('*')):
 if p.is_file():h.update(str(p.relative_to(provenance['checkpoint'])).encode());h.update(digest(p).encode())
assert h.hexdigest()==provenance['checkpoint_sha256']==read(OLD/'historical_byte_and_checkpoint_checks.json')['historical_FM_checkpoint_sha256']
original_failure=[read(p) for p in (RUN/'fm_rfnet').glob('failure_*.json')]
assert all(f['model']=='fm' and f['UTC']<'2026-11-18T20:49:30Z' for f in original_failure)
write(OUT/'training_completion_audit.json',dict(status='PASS',models=audits,cache=dict(trials=2,predictions=90832,all_chunk_hashes_verified=True,
 stage1_checkpoint=train['stage1_checkpoint'],stage1_model_sha256=train['stage1_model_sha256'],oracle=False),
 recovered_earlier_failures=original_failure,unrecovered_failures=False,historical_FM_checkpoint_sha256=h.hexdigest(),
 historical_FM_prediction_sha256=digest(oldfm),all100_partial_and_GT_bytes_match_historical=True,wall_seconds=time.monotonic()-start))
write(OUT/'training_trajectories.json',trajectories)
write(OUT/'protocol.json',dict(object_ids=ids,view=0,reference_points=16384,output_points=16384,native_coordinates=True,
 new_noise='SHA256(object_id|view0) uint32 little endian fold_in(PRNGKey2026)',
 historical_noise=historical['historical_FM_protocol']['seed_definition'],selection='frozen scheduled100car seed2026 minimum CD-L1, earliest ties',
 RF_best_update=audits['rfnet']['best']['checkpoint']['updates'],RF_final_update=120000,FM_source_update=50000,
 coverage=[.02,.04],missing='GT nearest partial distance>.03',lower='GT Y<=25th percentile',no_best_of_K=True,no_official_test=True))
print('CPU_COMPLETION_AND_PROVENANCE_AUDIT_PASS',flush=True)
