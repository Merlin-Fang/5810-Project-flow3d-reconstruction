"""Isolated post-training E2 inference and statistical diagnostics. No production writes."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUNS={'vanilla':ROOT/'runs/car_fm_capacity_baseline_20261011_174741_628752',
      'E2.1':ROOT/'runs/E2.1_standard_patch_20261104_102130_848746',
      'E2.2':ROOT/'runs/E2.2_anchor_patch_20261104_102130_869500'}
VISIBLE=[('f8396813f9b4a1db40171a0815622f3f',2028),('bc1f5cf1f280065ce071bb57038d698c',2027),('1166b049a7230db9f50f5d46dfed0533',2027)]

def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 import numpy as np
 def convert(x):
  if isinstance(x,(np.ndarray,)):return x.tolist()
  if isinstance(x,np.generic):return x.item()
  if isinstance(x,Path):return str(x)
  raise TypeError(type(x))
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(value,default=convert,indent=2,allow_nan=False)+'\n')
def progress(msg):print(datetime.now(timezone.utc).isoformat(),msg,flush=True)
def save_csv(path,records):
 if not records:return
 keys=list(dict.fromkeys(k for row in records for k in row))
 with Path(path).open('w') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for row in records:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
def setup():
 from ml_collections import ConfigDict
 from data_processing import PointCloudDataset
 from data_processing.dataset import protect_official_test_split
 configs={k:ConfigDict(read(v/'config.json')) for k,v in RUNS.items()}
 c=configs['E2.1'];protect_official_test_split(c.data_root)
 for value in configs.values():
  value.data_splits=('train','val');value.use_wandb=False
  value.eval_seed=2026;value.eval_seed_protocol='object_hash_v1';value.num_integration_steps=50
 return configs,PointCloudDataset.build(c)
def descriptors(y):
 import numpy as np
 box=np.quantile(y,.99,axis=0)-np.quantile(y,.01,axis=0)
 hist=np.histogramdd(y,bins=[np.linspace(-.55,.55,5)]*3)[0].ravel()/len(y)
 return np.r_[box,np.quantile(y,[.1,.5,.9],axis=0).ravel(),hist]
def shape(y):
 import numpy as np
 lo,hi=np.quantile(y,[.01,.99],axis=0)
 return dict(bbox_01_99=(hi-lo).tolist(),centroid=y.mean(axis=0).tolist(),coordinate_std=y.std(axis=0).tolist())
def rms(x):
 import numpy as np
 return float(np.sqrt(np.mean(np.square(x))))
def effects(y,base,gt,other=None):
 import numpy as np
 from src.flow3d.evaluation.metrics import chamfer_distance as cd
 result=dict(change_cd=cd(y,base)['chamfer_l1'],change_pointwise_rms=rms(y-base),own_gt_cd=cd(y,gt)['chamfer_l1'],**shape(y))
 if other is not None:result['other_gt_cd']=cd(y,other)['chamfer_l1']
 return result

def gpu(args):
 os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',XLA_PYTHON_CLIENT_PREALLOCATE='false',WANDB_MODE='offline')
 os.environ.setdefault('XLA_FLAGS','--xla_gpu_deterministic_ops=true')
 import jax
 import jax.numpy as jnp
 import numpy as np
 from flax import nnx
 from data_processing.batching import batch_to_model_arrays
 from models import build_model
 from models.patch_fm import condition,sample
 from models.ca_enc_fm import _sample as vanilla_sample
 from src.flow3d.evaluation.evaluate import encode,evaluation_key
 from src.flow3d.evaluation.metrics import chamfer_distance as cd
 from src.flow3d.training.checkpoints import restore_model_parameters
 from src.flow3d.training.device_monitor import DeviceMonitor
 configs,dataset=setup();out=args.output
 monitor=DeviceMonitor(args.gpu,out/'gpu_telemetry.jsonl')
 models={};identities={}
 for name,config in configs.items():
  path=(RUNS[name]/'checkpoints/best/60000')
  model=build_model(config);restore_model_parameters(model,path);models[name]=model
  identities[name]=dict(run_dir=RUNS[name],checkpoint=path,source_distribution=config.get('source_distribution','standard'),sigma=config.get('source_sigma',1),config=config.to_dict())
 write(out/'checkpoint_identities.json',identities)
 @nnx.jit
 def geometry(m,x,mask):return m.geometry(x,mask=mask)
 @nnx.jit
 def feature(m,z,a):return m.decoder.patch_features(z[None],a[None])[0]
 @nnx.jit
 def field(m,x,t,z,a,f):return m.decoder(x,jnp.full(x.shape[:2],t),jnp.broadcast_to(z[None],(len(a),*z.shape)),a,f)
 @nnx.jit(static_argnames=('steps',))
 def trajectory(m,z,a,f,epsilon,*,steps=50,source_anchors=None):
  sa=a if source_anchors is None else source_anchors
  x=m.source(epsilon,sa);z=jnp.broadcast_to(z[None],(len(a),*z.shape))
  def advance(x,i):
   v=m.decoder(x,jnp.full(x.shape[:2],i/steps),z,a,f)
   x=x+v/steps
   return x,x
  final,states=jax.lax.scan(advance,x,jnp.arange(steps))
  return final.reshape(16384,3),jnp.concatenate((m.source(epsilon,sa)[None],states))
 def obs_arrays(split,obj,view=0):
  obs,mask,_=batch_to_model_arrays(dataset.batch(split,[(obj,view)]),width=2048)
  return jax.device_put(obs),jax.device_put(mask)
 def values(name,obs,mask):
  if name=='vanilla':return (encode(models[name],obs,mask)[0],)
  return tuple(v[0] for v in condition(models[name],obs,mask))
 def generate(name,v,key,steps=50):
  monitor.check()
  if name=='vanilla':return np.asarray(vanilla_sample(models[name],v[0],key,16384,3,steps))
  return np.asarray(sample(models[name],v,key,steps=steps))
 ids=list(dataset.val_ids);cohort=[ids[i] for i in np.linspace(0,99,12,dtype=int)]
 train_ids=[dataset.train_ids[i] for i in np.linspace(0,len(dataset.train_ids)-1,512,dtype=int)]
 write(out/'cohorts.json',dict(validation_ids=ids,diversity_ids=cohort,train_probe_ids=train_ids,train_probe_views=[0,7],visible=VISIBLE))
 # Representation extraction uses fixed real scans; batch padding only repeats already valid rows.
 def harvest(pairs,split):
  vz=[];ez=[];aa=[];f1=[];f2=[]
  for start in range(0,len(pairs),16):
   part=pairs[start:start+16];n=len(part);padded=part+[part[-1]]*(16-n)
   obs,mask,_=batch_to_model_arrays(dataset.batch(split,padded),width=2048)
   obs,mask=jax.device_put(obs),jax.device_put(mask)
   vz.extend(np.asarray(encode(models['vanilla'],obs,mask))[:n])
   z,a,_=geometry(models['E2.1'],obs,mask);ez.extend(np.asarray(z)[:n]);aa.extend(np.asarray(a)[:n])
   if split=='val':
    f1.extend(np.asarray(condition(models['E2.1'],obs,mask)[2])[:n]);f2.extend(np.asarray(condition(models['E2.2'],obs,mask)[2])[:n])
   monitor.check()
  return np.array(vz),np.array(ez),np.array(aa),np.array(f1),np.array(f2)
 progress('extracting frozen encoder representations on 512 train objects, two views each')
 tp=[(obj,view) for obj in train_ids for view in (0,7)]
 vz,ez,aa,_,_=harvest(tp,'train')
 np.savez(out/'train_representations.npz',vanilla=vz,e2=ez,anchors=aa,targets=np.array([descriptors(dataset.ground_truth('train',obj)) for obj,_ in tp]))
 vp=[(obj,0) for obj in ids];vz,ez,aa,f1,f2=harvest(vp,'val')
 np.savez(out/'validation_representations.npz',vanilla=vz,e2=ez,anchors=aa,features_e21=f1,features_e22=f2,targets=np.array([descriptors(dataset.ground_truth('val',obj)) for obj in ids]))
 view_ids=train_ids[::32];mv=[(obj,v) for obj in view_ids for v in range(8)]
 vzm,ezm,am,_,_=harvest(mv,'train');np.savez(out/'multiview_representations.npz',vanilla=vzm,e2=ezm,anchors=am)
 write(out/'multiview_ids.json',view_ids)
 vals={'vanilla':[(jax.device_put(vz[i]),) for i in range(100)],
       'E2.1':[(jax.device_put(ez[i]),jax.device_put(aa[i]),jax.device_put(f1[i])) for i in range(100)],
       'E2.2':[(jax.device_put(ez[i]),jax.device_put(aa[i]),jax.device_put(f2[i])) for i in range(100)]}
 progress('regenerating matched-key Vanilla predictions on all 100 validation cars')
 vanilla=[]
 for i,obj in enumerate(ids):
  vanilla.append(generate('vanilla',vals['vanilla'][i],evaluation_key(configs['vanilla'],obj,i)))
 np.save(out/'vanilla_validation_predictions.npy',np.array(vanilla))
 # Reproduce three cited seed examples from both possible E2 source folders.
 reproduced=[]
 for short,seed in VISIBLE:
  obj='02958343/'+short;i=ids.index(obj)
  arrays={}
  for name in models:
   key=evaluation_key(configs[name],obj,i,seed=seed);p=generate(name,vals[name][i],key)
   np.save(out/f'reproduced_{name}_{short}_{seed}.npy',p)
   saved=RUNS[name]/'evaluation'/f'{short}_seed_{seed}.npy'
   row=dict(model=name,object_id=obj,seed=seed,key=np.asarray(jax.random.key_data(key)),checkpoint=identities[name]['checkpoint'],original_figure=saved.with_suffix('.png') if saved.exists() else None)
   if saved.exists():
    row['max_abs_reproduction_error']=float(abs(p-np.load(saved)).max());row['saved_array']=saved
    assert row['max_abs_reproduction_error']<2e-5
   reproduced.append(row)
 write(out/'reproduced_examples.json',reproduced)
 # Constant noise across natural conditioning changes. All models see the same flat Gaussian.
 key=evaluation_key(configs['E2.1'],cohort[0],0,seed=2026)
 epsilon=jax.random.normal(key,(64,256,3))
 assert np.array_equal(np.asarray(epsilon).reshape(-1),np.asarray(jax.random.normal(key,(1,16384,3))).reshape(-1))
 write(out/'fixed_noise_protocol.json',dict(reference_object=cohort[0],seed=2026,key=np.asarray(jax.random.key_data(key)),gaussian_flat_values_identical_across_models=True,euler_steps=50))
 (out/'fixed_noise').mkdir(exist_ok=True)
 fixed={}
 for name in models:
  fixed[name]=[]
  for obj in cohort:
   p=generate(name,vals[name][ids.index(obj)],key);fixed[name].append(p)
   np.save(out/'fixed_noise'/f'{name}_{ids.index(obj):03d}.npy',p)
 # Contrasting pairs selected only by GT pairwise CD in the prespecified 12-object cohort.
 ranked=sorted([(cd(dataset.ground_truth('val',a),dataset.ground_truth('val',b))['chamfer_l1'],a,b) for i,a in enumerate(cohort) for b in cohort[i+1:]],reverse=True)
 pairs=[];used=set()
 for d,a,b in ranked:
  if a not in used and b not in used:pairs.append((a,b,d));used|={a,b}
  if len(pairs)==3:break
 write(out/'conditioning_pairs.json',pairs)
 interventions=[];velocity=[];finite_difference=[];stochastic=[];observations=[];euler=[]
 for name in models:
  for obj in cohort[:4]:
   i=ids.index(obj);base=fixed[name][cohort.index(obj)]
   for seed in (2027,2028):
    other=generate(name,vals[name][i],evaluation_key(configs[name],cohort[0],0,seed=seed))
    stochastic.append(dict(model=name,object_id=obj,seed=seed,**effects(other,base,dataset.ground_truth('val',obj))))
 for name in ('E2.1','E2.2'):
  m=models[name]
  progress('causal component interventions '+name)
  for pair_index,(obj,other,gt_delta) in enumerate(pairs):
   i,j=ids.index(obj),ids.index(other);z,a,f=vals[name][i];zb,ab,fb=vals[name][j]
   ft=feature(m,zb,a);fa=feature(m,z,ab)
   perm=jax.random.permutation(jax.random.key(7001),64)
   conditions={'consistent_A':(z,a,f,a),'tokens_B':(zb,a,ft,a),'anchors_B':(z,ab,fa,ab),
               'consistent_B':(zb,ab,fb,ab),'features_shuffled':(z,a,f[perm],a),'features_zero':(z,a,jnp.zeros_like(f),a),
               'direct_tokens_B_fixed_features':(zb,a,f,a),'features_B_fixed_tokens_anchors':(z,a,ft,a),
               'anchors_B_source_A':(z,ab,fa,a),'source_B_only':(z,a,f,ab)}
   base,states=trajectory(m,z,a,f,epsilon,steps=50);base=np.asarray(base)
   official=generate(name,(z,a,f),key)
   assert abs(base-official).max()<2e-5
   np.save(out/f'trajectory_{name}_{pair_index}.npy',np.asarray(states)[[0,5,12,25,37,45,50]])
   for label,(zz,ax,ff,sa) in conditions.items():
    pred,_=trajectory(m,zz,ax,ff,epsilon,steps=50,source_anchors=sa);pred=np.asarray(pred)
    row=dict(model=name,pair=pair_index,object_A=obj,object_B=other,condition=label,gt_between_cd=gt_delta,
             tokens_rms_change=rms(np.asarray(zz-z)),anchors_rms_change=rms(np.asarray(ax-a)),features_rms_change=rms(np.asarray(ff-f)),
             source_anchors_move=name=='E2.2' and not np.array_equal(sa,a),**effects(pred,base,dataset.ground_truth('val',obj),dataset.ground_truth('val',other)))
    row['change_over_gt_between']=row['change_cd']/gt_delta
    interventions.append(row)
    if pair_index==0:np.save(out/f'intervention_{name}_{label}.npy',pred)
    for ti in (5,25,45):
     state=states[ti];v0=np.asarray(field(m,state,ti/50,z,a,f));vv=np.asarray(field(m,state,ti/50,zz,ax,ff))
     velocity.append(dict(model=name,pair=pair_index,condition=label,time=ti/50,field_rms_change=rms(vv-v0),base_velocity_rms=rms(v0),relative_field_change=rms(vv-v0)/max(rms(v0),1e-10)))
   state=states[25];v0=np.asarray(field(m,state,.5,z,a,f))
   for component,direction in [('tokens',zb-z),('anchors',ab-a),('features',ft-f)]:
    for alpha in (.01,.1):
     zz=z+alpha*direction if component=='tokens' else z
     ax=a+alpha*direction if component=='anchors' else a
     ff=f+alpha*direction if component=='features' else feature(m,zz,ax)
     change=np.asarray(field(m,state,.5,zz,ax,ff))-v0
     finite_difference.append(dict(model=name,pair=pair_index,component=component,alpha=alpha,natural_direction_rms=rms(np.asarray(direction)),input_rms_change=alpha*rms(np.asarray(direction)),velocity_rms_change=rms(change),change_over_base_velocity=rms(change)/max(rms(v0),1e-10),change_per_natural_fraction=rms(change)/alpha))
  progress('Euler and observation perturbations '+name)
 # View/subsampling/noise tests include both train multiview and held-out valid scans.
 for name in models:
  for obj in cohort[:3]:
   i=ids.index(obj);raw=np.asarray(dataset.example('val',obj).observation)
   base=fixed[name][cohort.index(obj)];v0=vals[name][i]
   rng=np.random.default_rng(8001)
   variants={'half_points':raw[rng.choice(len(raw),max(1,len(raw)//2),replace=False)],'noise_sigma_0001':raw+rng.normal(0,.001,raw.shape).astype(np.float32)}
   for label,points in variants.items():
    x=np.zeros((1,2048,3),np.float32);mask=np.zeros((1,2048),bool);x[0,:len(points)]=points;mask[0,:len(points)]=True
    vv=values(name,jax.device_put(x),jax.device_put(mask));pred=generate(name,vv,key)
    observations.append(dict(model=name,object_id=obj,change=label,token_rms_change=rms(np.asarray(vv[0]-v0[0])),anchor_rms_change=rms(np.asarray(vv[1]-v0[1])) if name!='vanilla' else None,**effects(pred,base,dataset.ground_truth('val',obj))))
  for obj in view_ids[:3]:
   v0=values(name,*obs_arrays('train',obj,0));base=generate(name,v0,key)
   for view in (3,7):
    vv=values(name,*obs_arrays('train',obj,view));pred=generate(name,vv,key)
    observations.append(dict(model=name,object_id=obj,change='released_view_'+str(view),token_rms_change=rms(np.asarray(vv[0]-v0[0])),anchor_rms_change=rms(np.asarray(vv[1]-v0[1])) if name!='vanilla' else None,**effects(pred,base,dataset.ground_truth('train',obj))))
  for obj in cohort[:8]:
   i=ids.index(obj);objkey=evaluation_key(configs[name],obj,i)
   for steps in (20,50,100):
    pred=generate(name,vals[name][i],objkey,steps=steps)
    np.save(out/f'euler_{name}_{i:03d}_{steps}.npy',pred)
    euler.append(dict(model=name,object_id=obj,steps=steps,**cd(pred,dataset.ground_truth('val',obj)),**shape(pred)))
 save_csv(out/'conditioning_interventions.csv',interventions);write(out/'conditioning_interventions.json',interventions)
 save_csv(out/'velocity_interventions.csv',velocity);write(out/'velocity_interventions.json',velocity)
 save_csv(out/'finite_differences.csv',finite_difference);write(out/'finite_differences.json',finite_difference)
 write(out/'stochastic_controls.json',stochastic);write(out/'observation_sensitivity.json',observations);write(out/'euler.json',euler)
 # Explicit full-cloud comparison pairs, point labels and natural descriptor changes are analyzed on CPU.
 write(out/'gpu_complete.json',dict(status='PASS',gpu=args.gpu,device=str(jax.devices()[0]),monitor=monitor.summary(),inference_only=True,test_accessed=False))
 monitor.close();progress('GPU inference and encoder harvest complete')

def representation_stats(x):
 import numpy as np
 x=np.asarray(x,dtype=np.float64);flat=x.reshape(len(x),-1);center=flat-flat.mean(0)
 eig=np.maximum(np.linalg.eigvalsh(center@center.T/len(x)),0)[::-1];p=eig/max(eig.sum(),1e-20);positive=p>1e-12
 unit=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
 cosine=np.einsum('nid,njd->nij',unit,unit)
 pooled=x.mean(axis=1);pu=pooled/np.maximum(np.linalg.norm(pooled,axis=-1,keepdims=True),1e-12)
 c=pooled-pooled.mean(0);cu=c/np.maximum(np.linalg.norm(c,axis=-1,keepdims=True),1e-12)
 norms=np.linalg.norm(x,axis=-1)
 return dict(token_norm_quantiles=np.quantile(norms,[.05,.5,.95]).tolist(),across_object_coordinate_variance=float(np.var(flat,axis=0).mean()),
             within_object_token_variance=float(np.var(x,axis=1).mean()),within_object_mean_token_cosine=float((cosine.sum()-len(x)*x.shape[1])/(len(x)*x.shape[1]*(x.shape[1]-1))),
             between_object_pooled_cosine=float((np.square(pu.sum(0)).sum()-len(x))/(len(x)*(len(x)-1))),
             between_object_centered_pooled_cosine=float((np.square(cu.sum(0)).sum()-len(x))/(len(x)*(len(x)-1))),
             centered_effective_rank=float(np.exp(-np.sum(p[positive]*np.log(p[positive])))),participation_rank=float(1/max(np.square(p).sum(),1e-20)),
             variance_fraction_first=float(p[0]),variance_fraction_top10=float(p[:10].sum()),singular_values=np.sqrt(eig).tolist())

def local_surface(points,target=None):
 import numpy as np
 from scipy.spatial import cKDTree
 idx=np.linspace(0,len(points)-1,min(1024,len(points)),dtype=int);q=points[idx]
 dist,nn=cKDTree(points).query(q,k=32);neighborhood=points[nn];center=neighborhood.mean(axis=1)
 xx=neighborhood-center[:,None];cov=np.einsum('nki,nkj->nij',xx,xx)/32;eig=np.linalg.eigvalsh(cov)
 result=dict(local_thickness_2sqrt_lambda_min=float(np.mean(2*np.sqrt(np.maximum(eig[:,0],0)))),
             local_min_eigenvalue_fraction=float(np.mean(eig[:,0]/np.maximum(eig.sum(axis=-1),1e-12))),
             local_planarity=float(np.mean((eig[:,1]-eig[:,0])/np.maximum(eig[:,2],1e-12))),
             mean_knn32_radius=float(dist[:,-1].mean()))
 if target is not None:
  dt,ni=cKDTree(target).query(points);sub=target[cKDTree(target).query(q,k=32)[1]];mean=sub.mean(axis=1);delta=sub-mean[:,None]
  ev,vec=np.linalg.eigh(np.einsum('nki,nkj->nij',delta,delta)/32)
  plane=np.abs(np.sum((q-mean)*vec[:,:,0],axis=-1))
  result.update(prediction_gt_distance_quantiles=np.quantile(dt,[.5,.9,.95,.99]).tolist(),off_surface_001=float(np.mean(dt>.01)),off_surface_002=float(np.mean(dt>.02)),off_surface_005=float(np.mean(dt>.05)),gt_local_plane_abs_distance_mean=float(plane.mean()),gt_local_plane_abs_distance_p90=float(np.quantile(plane,.9)))
 return result

def covariance_patch(patches):
 import numpy as np
 cent=patches.mean(1);xx=patches-cent[:,None];cov=np.einsum('nki,nkj->nij',xx,xx)/patches.shape[1];eig=np.linalg.eigvalsh(cov)
 return dict(radius_centroid_mean=float(np.linalg.norm(xx,axis=-1).max(1).mean()),rms_spread_centroid=float(np.sqrt(np.square(xx).sum(-1).mean())),
             patch_covariance_thickness=float(np.mean(2*np.sqrt(np.maximum(eig[:,0],0)))),patch_min_eigenvalue_fraction=float(np.mean(eig[:,0]/np.maximum(eig.sum(1),1e-12))))

def panels(path,clouds,title,*,section=False):
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 if section:
  fig,axes=plt.subplots(1,len(clouds),figsize=(4*len(clouds),4),sharex=True,sharey=True)
  for ax,(name,p) in zip(axes,clouds.items()):
   p=p[abs(p[:,0])<.025];ax.scatter(p[:,2],p[:,1],s=.5);ax.set(title=name,xlabel='z',ylabel='y',xlim=(-.65,.65),ylim=(-.65,.65));ax.set_aspect('equal');ax.grid(alpha=.2)
 else:
  fig=plt.figure(figsize=(4*len(clouds),8));extent=max(.55,max(float(abs(p).max()) for p in clouds.values()))*1.05
  for row,(el,az) in enumerate(((25,45),(15,135))):
   for col,(name,p) in enumerate(clouds.items()):
    ax=fig.add_subplot(2,len(clouds),row*len(clouds)+col+1,projection='3d')
    ax.scatter(*p.T,s=.35,alpha=.7);ax.set(title=name,xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent))
    ax.view_init(el,az,vertical_axis='y');ax.set_box_aspect((1,1,1))
 fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)

def cpu(args):
 import numpy as np
 from scipy.spatial import cKDTree
 from scipy.spatial.distance import cdist
 from scipy.optimize import linear_sum_assignment
 from scipy.stats import spearmanr
 from src.flow3d.data.patch_sampling import PatchCache,match_anchors
 from src.flow3d.evaluation.metrics import chamfer_distance as cd
 from src.flow3d.evaluation.e2 import patch_diagnostics,patch_picture
 configs,dataset=setup();out=args.output;cohorts=read(out/'cohorts.json');ids=cohorts['validation_ids'];cohort=cohorts['diversity_ids'];train_ids=cohorts['train_probe_ids']
 cache=PatchCache(configs['E2.1'],dataset);representations=np.load(out/'validation_representations.npz');train=np.load(out/'train_representations.npz')
 surfaces=[];patchstats=[];oracles=[];oracle_bias=[];preds={'vanilla':np.load(out/'vanilla_validation_predictions.npy',mmap_mode='r')}
 for name in ('E2.1','E2.2'):preds[name]=np.load(RUNS[name]/'evaluation/validation_predictions.npy',mmap_mode='r')
 progress('measuring all 100 clouds and three-seed GT oracle assembly')
 for i,obj in enumerate(ids):
  y=np.asarray(dataset.ground_truth('val',obj));refs,neighbors,stats=cache.get('val',obj);centers=y[refs];a=representations['anchors'][i];perm=match_anchors(a,centers)
  # Exact expected count per original GT row under 64 independent region draws.
  expected=np.zeros(16384);prob_unseen=np.ones(16384)
  for r in range(64):
   valid=neighbors[r,:stats['candidate_counts'][r]];expected[valid]+=256/len(valid);prob_unseen[valid]*=1-256/len(valid)
  oracle_bias.append(dict(object_id=obj,expected_frequency_quantiles=np.quantile(expected,[0,.05,.5,.95,1]),expected_frequency_cv=float(expected.std()/expected.mean()),expected_unique_fraction=float(np.mean(1-prob_unseen))))
  for seed in (2026,2027,2028):
   rng=np.random.default_rng(seed);patch_indices=np.stack([rng.choice(neighbors[r,:stats['candidate_counts'][r]],256,replace=False) for r in range(64)])
   p=y[patch_indices.reshape(-1)]
   assert np.max(cKDTree(y).query(p)[0])<1e-10
   for control,pred in [('patch_oracle',p),('uniform_with_replacement',y[rng.choice(16384,16384,replace=True)]),('all_GT_once',y)]:
    oracles.append(dict(object_id=obj,seed=seed,control=control,**cd(pred,y),unique_coordinate_fraction=len(np.unique(pred,axis=0))/16384,
                        **({k:v for k,v in patch_diagnostics(pred,a,y).items() if 'coverage' in k or 'missing' in k or 'density' in k})))
   if seed==2026:target_patches=y[patch_indices[perm]]
  surfaces.append(dict(model='GT',object_id=obj,**local_surface(y),**shape(y)))
  for name,points in preds.items():
   p=np.asarray(points[i]);surfaces.append(dict(model=name,object_id=obj,**cd(p,y),**local_surface(p,y),**shape(p)))
   if name!='vanilla':
    pp=p.reshape(64,256,3);pc=pp.mean(1);tc=target_patches.mean(1)
    row=dict(model=name,object_id=obj,**covariance_patch(pp),gt_patch=covariance_patch(target_patches),
             centroid_to_matched_ref_mean=float(np.linalg.norm(pc-centers[perm],axis=-1).mean()),
             centroid_to_gt_patch_centroid_mean=float(np.linalg.norm(pc-tc,axis=-1).mean()),
             anchor_to_matched_ref_mean=float(np.linalg.norm(a-centers[perm],axis=-1).mean()),
             anchor_error_over_actual_patch_radius=float(np.mean(np.linalg.norm(a-centers[perm],axis=-1)/np.linalg.norm(target_patches-centers[perm,None],axis=-1).max(1))))
    patchstats.append(row)
  if i%25==0:progress('surface/oracle car '+str(i))
 write(out/'surface_statistics.json',surfaces);save_csv(out/'surface_statistics.csv',surfaces)
 write(out/'patch_statistics.json',patchstats);write(out/'oracle_assembly.json',oracles);save_csv(out/'oracle_assembly.csv',oracles);write(out/'oracle_selection_bias.json',oracle_bias)
 # Fixed-noise inter-instance diversity, own versus other GT, and descriptor response.
 progress('fixed-noise inter-instance geometry analysis')
 cloudsets={'GT':[np.asarray(dataset.ground_truth('val',obj)) for obj in cohort]}
 cloudsets.update({name:[np.load(out/'fixed_noise'/f'{name}_{ids.index(obj):03d}.npy') for obj in cohort] for name in preds})
 matrices={};diversity={};allpairs=[]
 for name,clouds in cloudsets.items():
  n=len(clouds);matrix=np.zeros((n,n));own=np.zeros((n,n))
  for i in range(n):
   for j in range(i+1,n):matrix[i,j]=matrix[j,i]=cd(clouds[i],clouds[j])['chamfer_l1']
   for j in range(n):own[i,j]=cd(clouds[i],cloudsets['GT'][j])['chamfer_l1']
  off=matrix[np.triu_indices(n,1)];gtmat=matrices.get('GT',matrix);gm=gtmat[np.triu_indices(n,1)]
  dims=np.array([shape(p)['bbox_01_99'] for p in clouds]);gd=np.array([shape(p)['bbox_01_99'] for p in cloudsets['GT']])
  diversity[name]=dict(mean_pairwise_cd=float(off.mean()),pairwise_cd_quantiles=np.quantile(off,[.1,.5,.9]),ratio_to_gt=float(off.mean()/gm.mean()),
                      own_gt_cd=float(np.diag(own).mean()),other_gt_cd=float(own[~np.eye(n,dtype=bool)].mean()),own_gt_nearest_retrieval_fraction=float(np.mean(own.argmin(1)==np.arange(n))),
                      own_better_than_other_fraction=float(np.mean(np.diag(own)[:,None]<own,where=~np.eye(n,dtype=bool))),
                      bbox_std_by_axis=dims.std(0),bbox_variance_ratio_to_gt=float(np.square(dims.std(0)).sum()/np.square(gd.std(0)).sum()),
                      bbox_axis_correlations=[float(np.corrcoef(dims[:,j],gd[:,j])[0,1]) for j in range(3)])
  matrices[name]=matrix
  for i in range(n):
   for j in range(n):allpairs.append(dict(model=name,object_A=cohort[i],object_B=cohort[j],pred_pred_cd=matrix[i,j],pred_A_gt_B_cd=own[i,j]))
 write(out/'diversity.json',diversity);save_csv(out/'pairwise_distances.csv',allpairs)
 # Encoder statistics and train-only ridge probes, with object-grouped fit/calibration split.
 progress('encoder information statistics and train-only linear probes')
 multiview=np.load(out/'multiview_representations.npz');rep={};probes=[];sv={}
 target_train=train['targets'];target_val=representations['targets'];target_mean=target_train[:800].mean(0)
 # The first 400/512 train objects fit; remaining 112 calibrate regularization, never validation.
 fit=np.arange(800);hold=np.arange(800,1024)
 for encoder in ('vanilla','e2'):
  v=representations[encoder];s=representation_stats(v);mv=multiview[encoder].reshape(16,8,32,128)
  s['within_car_across_view_variance']=float(np.var(mv,axis=1).mean());s['across_car_mean_view_variance']=float(np.var(mv.mean(1),axis=0).mean())
  rep[encoder]=s;sv[encoder]=s['singular_values']
  for pooling in ('flatten','mean_tokens'):
   raw_train=train[encoder];raw_val=v
   tx=raw_train.reshape(len(raw_train),-1) if pooling=='flatten' else raw_train.mean(1)
   vx=raw_val.reshape(len(raw_val),-1) if pooling=='flatten' else raw_val.mean(1)
   mean=tx[fit].mean(0);scale=max(rms(tx[fit]-mean),1e-10);xx=(tx-mean)/scale;vv=(vx-mean)/scale;dim=xx.shape[1]
   gram=xx[fit]@xx[fit].T/dim;ev,u=np.linalg.eigh(gram.astype(np.float64));uy=u.T@(target_train[fit]-target_mean)
   candidate=[]
   for lam in (.001,.01,.1):
    alpha=u@(uy/(np.maximum(ev,0)+len(fit)*lam)[:,None]);hp=target_mean+(xx[hold]@xx[fit].T/dim)@alpha
    # Geometry descriptor components standardized using training-target spread.
    denom=np.maximum(target_train[fit].std(0),.001)
    score=float(np.mean(np.square((hp-target_train[hold])/denom)))
    candidate.append((score,lam))
   chosen=min(candidate)[1]
   # Refit the same algorithm on all train objects only.
   mean=tx.mean(0);scale=max(rms(tx-mean),1e-10);xx=(tx-mean)/scale;vv=(vx-mean)/scale
   mu=target_train.mean(0);gram=xx@xx.T/dim
   alpha=np.linalg.solve(gram.astype(np.float64)+len(xx)*chosen*np.eye(len(xx)),target_train-mu)
   prediction=mu+(vv@xx.T/dim)@alpha
   np.save(out/f'probe_{encoder}_{pooling}_prediction.npy',prediction)
   for group,cols in [('bbox',slice(0,3)),('coordinate_quantiles',slice(3,12)),('coarse_occupancy_4x4x4',slice(12,None))]:
    mse=float(np.mean(np.square(prediction[:,cols]-target_val[:,cols])));base=float(np.mean(np.square(mu[cols]-target_val[:,cols])))
    probes.append(dict(encoder=encoder,pooling=pooling,target=group,lambda_selected_train_only=chosen,train_calibration_scores=candidate,val_mse=mse,mean_predictor_mse=base,r2_against_train_mean=1-mse/base,val_rmse=float(np.sqrt(mse))))
 # Linear CKA after centering sample representations; not proof of equivalent decodable info.
 xv=representations['vanilla'].reshape(100,-1);xe=representations['e2'].reshape(100,-1);xv=xv-xv.mean(0);xe=xe-xe.mean(0)
 kv=xv@xv.T;ke=xe@xe.T;rep['linear_cka']=float(np.sum(kv*ke)/np.sqrt(np.sum(kv*kv)*np.sum(ke*ke)))
 rep['feature_e21']=representation_stats(representations['features_e21']);rep['feature_e22']=representation_stats(representations['features_e22'])
 write(out/'encoder_statistics.json',rep);write(out/'geometry_probes.json',probes);save_csv(out/'geometry_probes.csv',probes)
 # Query identity: exact assignment changes plus physically meaningful reference displacement.
 progress('query identity and source-target coupling')
 assignments=np.load(Path(configs['E2.1'].assignment_cache)/'train_assignments.npy',mmap_mode='r').reshape(-1,8,64)
 aa=np.load(Path(configs['E2.1'].assignment_cache)/'train_anchors.npy',mmap_mode='r').reshape(-1,8,64,3)
 changed=assignments[:,1:]!=assignments[:,:1]
 query=dict(all_train_objects=len(assignments),view_to_view_assignment_change_fraction=float(changed.mean()),
            queries_stable_all_eight_views_fraction=float(np.mean(np.all(assignments==assignments[:,:1],axis=1))),
            anchor_rms_across_objects=rms(np.asarray(aa[:,0])-np.asarray(aa[:,0]).mean(0)),anchor_rms_across_views=rms(np.asarray(aa)-np.asarray(aa).mean(1,keepdims=True)))
 displacements=[];assigned=[];naturalanchors=[]
 for obj in train_ids[::4]:
  oi=dataset.train_ids.index(obj);yy=dataset.ground_truth('train',obj);rr,nn,ss=cache.get('train',obj);ref=yy[rr];pp=np.asarray(assignments[oi]);matched=ref[pp]
  dd=np.linalg.norm(matched[1:]-matched[:1],axis=-1);radii=np.asarray(ss['candidate_radius_per_region'])[pp[0]]
  displacements.append(dict(object_id=obj,mean_reference_displacement=float(dd.mean()),p90_reference_displacement=float(np.quantile(dd,.9)),mean_shift_over_candidate_radius=float(np.mean(dd/radii)),fraction_shift_over_one_radius=float(np.mean(dd>radii))))
  assigned.append(matched[0]);naturalanchors.append(np.asarray(aa[oi,0]))
 query.update(sampled_train_objects=len(displacements),physical_reference_displacements=displacements,
              matched_reference_rms_across_objects=rms(np.array(assigned)-np.mean(assigned,0)),predicted_anchor_rms_across_objects_subset=rms(np.array(naturalanchors)-np.mean(naturalanchors,0)))
 write(out/'query_identity.json',query)
 coupling=[];posterior=[];timings=[]
 for index in range(0,512,32):
  obj=train_ids[index];yy=dataset.ground_truth('train',obj);rr,nn,ss=cache.get('train',obj);anchors=train['anchors'][index*2];permutation=match_anchors(anchors,yy[rr]);rng=np.random.default_rng(9001+index)
  for q in rng.choice(64,8,replace=False):
   region=permutation[q];valid=nn[region,:ss['candidate_counts'][region]];candidates=yy[valid]
   for draw in range(3):
    target=candidates[rng.choice(len(candidates),256,replace=False)];epsilon=rng.normal(size=(256,3))
    for name,mean,sigma in [('E2.1',np.zeros(3),1.),('E2.2',anchors[q],.061)]:
     source=mean+sigma*epsilon;cost=cdist(source,target,'sqeuclidean');start=time.perf_counter();r,c=linear_sum_assignment(cost);elapsed=time.perf_counter()-start
     row=dict(model=name,object_id=obj,query=int(q),draw=draw,random_pair_vector_mse=float(np.mean(np.square(source-target).sum(-1))),assignment_vector_mse=float(cost[r,c].mean()),nn_lower_bound_vector_mse=float(cost.min(1).mean()),assignment_seconds=elapsed)
     row['relative_assignment_cost_reduction']=1-row['assignment_vector_mse']/row['random_pair_vector_mse'];coupling.append(row)
     if draw==0:
      for t in (.1,.5,.9):
       state=(1-t)*source[:32]+t*target[:32];centers=(1-t)*mean+t*candidates
       logw=-cdist(state,centers,'sqeuclidean')/(2*((1-t)*sigma)**2);logw-=logw.max(1,keepdims=True);w=np.exp(logw);w/=w.sum(1,keepdims=True)
       ey=w@candidates;second=w@np.square(candidates).sum(1);var=np.maximum(second-np.square(ey).sum(1),0)/(1-t)**2
       posterior.append(dict(model=name,object_id=obj,query=int(q),time=t,oracle_pointwise_conditional_velocity_coordinate_variance=float(var.mean()/3),posterior_effective_targets=float(np.mean(1/np.square(w).sum(1)))))
 write(out/'coupling_costs.json',coupling);save_csv(out/'coupling_costs.csv',coupling);write(out/'pointwise_velocity_variance.json',posterior)
 # Training histories and selected checkpoint selection evidence.
 history={}
 for name in ('E2.1','E2.2'):
  rows=[json.loads(s) for s in (RUNS[name]/'logs/metrics.jsonl').read_text().splitlines()];tr=[r for r in rows if r.get('event')=='train'];val=[r for r in rows if r.get('event')=='validation']
  history[name]=dict(summary=read(RUNS[name]/'summary.json'),validation=[dict(step=r['step'],metrics=r['metrics'],best=r['best']) for r in val],
                     train_windows=[dict(start=lo,end=hi,mean_loss=float(np.mean([r['loss'] for r in tr if lo<=r['step']<=hi])),median_gradient_norm=float(np.median([r['gradient_norm'] for r in tr if lo<=r['step']<=hi]))) for lo,hi in [(1000,5000),(10000,15000),(25000,30000),(40000,45000),(55000,60000)]])
 write(out/'training_history.json',history)
 # Euler thickness, trajectory evolution and representative full/section visualizations.
 ee=read(out/'euler.json')
 for row in ee:
  i=ids.index(row['object_id']);pp=np.load(out/f'euler_{row["model"]}_{i:03d}_{row["steps"]}.npy');row.update(local_surface(pp,dataset.ground_truth('val',row['object_id'])))
 write(out/'euler_surface.json',ee);save_csv(out/'euler_surface.csv',ee)
 trajectories=[]
 pairs=read(out/'conditioning_pairs.json')
 for name in ('E2.1','E2.2'):
  for pair_i,(obj,other,_) in enumerate(pairs):
   states=np.load(out/f'trajectory_{name}_{pair_i}.npy')
   for t,state in zip((0,.1,.24,.5,.74,.9,1.),states):
    pp=state.reshape(-1,3);trajectories.append(dict(model=name,pair=pair_i,time=t,**cd(pp,dataset.ground_truth('val',obj)),**local_surface(pp,dataset.ground_truth('val',obj))))
 write(out/'trajectory_geometry.json',trajectories)
 (out/'figures').mkdir(exist_ok=True)
 choices={}
 for name in ('E2.1','E2.2'):
  choices[name]={label:r['object_id'] for label,r in read(RUNS[name]/'validation_comparison.json')['selected_examples'].items()}
 for obj in set(x for choice in choices.values() for x in choice.values()):
  i=ids.index(obj);clouds={'GT':dataset.ground_truth('val',obj),**{n:np.asarray(p[i]) for n,p in preds.items()}}
  panels(out/'figures'/f'comparison_{obj.split("/")[-1]}.png',clouds,obj+' | seed 2026 object-hash; all 50 Euler')
  panels(out/'figures'/f'section_{obj.split("/")[-1]}.png',clouds,obj+' | abs(x)<.025',section=True)
 for short,seed in VISIBLE:
  obj='02958343/'+short;clouds={'GT':dataset.ground_truth('val',obj),**{name:np.load(out/f'reproduced_{name}_{short}_{seed}.npy') for name in preds}}
  panels(out/'figures'/f'reproduced_{short}_seed_{seed}.png',clouds,obj+f' | matched seed {seed}')
 for name in ('E2.1','E2.2'):
  obj=choices[name]['median'];i=ids.index(obj);patch_picture(np.asarray(preds[name][i]),representations['anchors'][i],out/'figures'/f'median_{name}_patches.png',obj)
  cloud={str(t):state.reshape(-1,3) for t,state in zip((0,.1,.24,.5,.74,.9,1.),np.load(out/f'trajectory_{name}_0.npy')) if t in (.1,.5,1.)}
  panels(out/'figures'/f'trajectory_{name}.png',cloud,name+' | fixed-noise trajectory')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,3,figsize=(15,4))
 for name in ('vanilla','e2'):ax[0].semilogy(sv[name][:50],label=name)
 ax[0].set(title='Centered encoder singular spectrum',xlabel='Direction',ylabel='sqrt eigenvalue');ax[0].legend()
 ax[1].bar(list(diversity),[diversity[k]['ratio_to_gt'] for k in diversity]);ax[1].set(title='Fixed-noise inter-instance CD / GT',ylabel='Ratio')
 for name in ('GT','vanilla','E2.1','E2.2'):
  rr=[x for x in surfaces if x['model']==name];ax[2].bar(name,np.mean([x['local_thickness_2sqrt_lambda_min'] for x in rr]))
 ax[2].set(title='kNN32 local thickness proxy',ylabel='2 sqrt(min covariance eigenvalue)')
 fig.tight_layout();fig.savefig(out/'figures/diagnosis_overview.png',dpi=160);plt.close(fig)
 write(out/'cpu_complete.json',dict(status='PASS',test_accessed=False,validation_clouds=100,oracle_seeds=[2026,2027,2028],train_probe_objects=512,validation_probe_objects=100,representative_choices=choices))
 progress('CPU geometry, representation, oracle, coupling and visual diagnostics complete')


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('gpu','cpu'));p.add_argument('--gpu',type=int,default=3);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 if not a.output.is_dir():raise ValueError('create isolated diagnostic root first')
 if a.phase=='gpu':gpu(a)
 else:cpu(a)

if __name__=='__main__':main()
