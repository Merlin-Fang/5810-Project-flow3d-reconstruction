"""GT-free E2 assembly, full validation, patch diagnostics and unattended reporting."""

import fcntl
import json
from pathlib import Path
import statistics
import time

import jax
import numpy as np
from scipy.spatial import cKDTree

from data_processing.batching import batch_to_model_arrays
from models.patch_fm import condition,sample
from .evaluate import evaluation_key,validation_ids
from .metrics import chamfer_distance
from .e1 import geometry_image,training_curves
from src.flow3d.training.logging import write_json

ROOT=Path(__file__).resolve().parents[3]


def infer(model,config,observations,mask,key):
    # This interface deliberately has no GT coordinates, reference IDs or matching.
    values=condition(model,observations,mask)
    conditioning=tuple(value[0] for value in values)
    prediction=sample(model,conditioning,key,steps=config.num_integration_steps)
    return prediction,values[1][0]


def patch_diagnostics(prediction,anchors,target):
    patches=prediction.reshape(64,256,3)
    gt_tree=cKDTree(target)
    to_gt,gt_index=gt_tree.query(prediction)
    to_pred=cKDTree(prediction).query(target)[0]
    centers=patches.mean(axis=1)
    drift=np.linalg.norm(centers-anchors,axis=1)
    counts=np.bincount(gt_index,minlength=len(target))
    label=np.repeat(np.arange(64),256)
    distances,neighbors=cKDTree(prediction).query(prediction,k=2)
    cross_close=(label[neighbors[:,1]]!=label)&(distances[:,1]<.005)
    nearest=cKDTree(anchors).query(anchors,k=5)[1][:,1:]
    covered=[set(a.tolist()) for a in gt_index.reshape(64,256)]
    pairs={tuple(sorted((i,int(j)))) for i,js in enumerate(nearest) for j in js}
    jaccard=[len(covered[a]&covered[b])/max(1,len(covered[a]|covered[b])) for a,b in pairs]
    return dict(patch_centroid_anchor_drift_mean=float(drift.mean()),patch_centroid_anchor_drift_p90=float(np.quantile(drift,.9)),
                mean_patch_radius_about_predicted_anchor=float(np.linalg.norm(patches-anchors[:,None],axis=-1).max(axis=1).mean()),
                gt_missing_fraction_at_002=float(np.mean(to_pred>.02)),off_surface_nn_fraction_at_002=float(np.mean(to_gt>.02)),
                distinct_gt_nn_index_coverage=float(np.mean(counts>0)),gt_nn_density_count_p95=float(np.quantile(counts,.95)),
                cross_patch_nearest_neighbor_fraction_at_0005=float(cross_close.mean()),
                neighboring_patch_gt_index_jaccard=float(np.mean(jaccard)),neighbor_patch_pairs=len(pairs))


def patch_picture(prediction,anchors,path,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    patches=prediction.reshape(64,256,3);extent=max(.05,float(abs(prediction).max())*1.05)
    fig=plt.figure(figsize=(12,5));colors=plt.cm.hsv(np.arange(64)/64)
    for i,(el,az) in enumerate([(25,45),(15,135)],1):
        ax=fig.add_subplot(1,2,i,projection='3d')
        for patch,color,anchor in zip(patches,colors,anchors):
            ax.scatter(*patch.T,s=.4,color=color,alpha=.7)
            ax.scatter(*anchor,s=12,color='black',marker='x')
        ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent))
        ax.view_init(el,az,vertical_axis='y');ax.set_box_aspect((1,1,1))
    fig.suptitle(title+' | color = fixed patch membership; black x = predicted anchor')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def evaluate_patch_validation(model,config,dataset,object_ids,*,keep=False):
    records=[];predictions={};anchor_outputs={}
    for index,obj in enumerate(object_ids):
        batch=dataset.batch('val',[(obj,0)])
        obs,mask,_=batch_to_model_arrays(batch,width=config.input_pad_width)
        obs,mask=jax.device_put(obs),jax.device_put(mask)
        key=evaluation_key(config,obj,index)
        if index==0:
            for _ in range(2):infer(model,config,obs,mask,key)[0].block_until_ready()
        started=time.perf_counter();prediction,anchors=infer(model,config,obs,mask,key)
        prediction.block_until_ready();seconds=time.perf_counter()-started
        prediction,anchors=np.asarray(prediction),np.asarray(anchors)
        if prediction.shape!=(16384,3) or not np.isfinite(prediction).all():raise FloatingPointError('invalid full E2 prediction')
        records.append(dict(object_id=obj,view=0,generation_key=np.asarray(jax.random.key_data(key)).tolist(),
                            inference_seconds=seconds,**chamfer_distance(prediction,batch.targets[0]),
                            patch=patch_diagnostics(prediction,anchors,batch.targets[0])))
        if keep or index==0:predictions[obj]=prediction;anchor_outputs[obj]=anchors
    metrics={name:float(np.mean([r[name] for r in records])) for name in
             ('chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction','inference_seconds')}
    metrics['n_clouds']=len(records)
    for name in records[0]['patch']:
        metrics['patch_'+name]=float(np.mean([r['patch'][name] for r in records]))
    if keep:return metrics,records,predictions,anchor_outputs
    return metrics,records,predictions[object_ids[0]]


def evaluate_patch_experiment(model,config,dataset,run_dir,selected_step):
    run_dir=Path(run_dir);destination=run_dir/'evaluation';destination.mkdir(exist_ok=True)
    metrics,records,predictions,anchors=evaluate_patch_validation(model,config,dataset,dataset.val_ids,keep=True)
    np.save(destination/'validation_predictions.npy',np.stack([predictions[obj] for obj in dataset.val_ids]))
    np.save(destination/'validation_anchors.npy',np.stack([anchors[obj] for obj in dataset.val_ids]))
    write_json(destination/'validation_ids.json',list(dataset.val_ids))
    ordered=sorted(records,key=lambda r:r['chamfer_l1'])
    selected={label:row for label,row in zip(('strong','median','poor'),(ordered[0],ordered[len(ordered)//2],ordered[-1]))}
    for label,row in selected.items():
        obj=row['object_id'];example=dataset.example('val',obj,view=0)
        np.save(destination/f'{label}_prediction.npy',predictions[obj])
        geometry_image(example,predictions[obj],destination/f'{label}_geometry.png',title=f'{config.experiment_id} | {label} | {obj}')
        geometry_image(example,predictions[obj],destination/f'{label}_section_x.png',title=label+' | native abs(x)<0.025',section=True)
        patch_picture(predictions[obj],anchors[obj],destination/f'{label}_patches.png',label)
    stability=[]
    for obj in validation_ids(dataset,4):
        obs,mask,_=batch_to_model_arrays(dataset.batch('val',[(obj,0)]),width=config.input_pad_width)
        example=dataset.example('val',obj,view=0)
        for seed in (2026,2027,2028):
            key=evaluation_key(config,obj,0,seed=seed)
            prediction,a=infer(model,config,jax.device_put(obs),jax.device_put(mask),key)
            prediction=np.asarray(prediction)
            name=f'{obj.split("/")[-1]}_seed_{seed}'
            np.save(destination/(name+'.npy'),prediction)
            geometry_image(example,prediction,destination/(name+'.png'),title=f'{obj} | seed {seed}')
            stability.append(dict(object_id=obj,seed=seed,**chamfer_distance(prediction,example.target)))
    historical={}
    for name,path in [('E1.1',ROOT/'runs/E1.1_set_pool_20261103_234649_092615/validation_comparison.json'),
                      ('E1.2',ROOT/'runs/E1.2_slice_attention_20261103_234649_112148/validation_comparison.json')]:
        saved=json.loads(path.read_text());by_id={r['object_id']:r for r in saved['per_cloud']}
        for row in records:
            if row['generation_key']!=by_id[row['object_id']]['generation_key']:raise ValueError('historical inference keys do not match')
        deltas=[r['chamfer_l1']-by_id[r['object_id']]['chamfer_l1'] for r in records]
        historical[name]=dict(source_artifact=str(path),metrics=saved['metrics'],mean_delta=float(np.mean(deltas)),
                              improved=int(np.sum(np.asarray(deltas)<0)))
        if 'vanilla' not in historical:
            vanilla={r['object_id']:r['vanilla'] for r in saved['paired']}
            if any(r['generation_key']!=vanilla[r['object_id']]['generation_key'] for r in records):raise ValueError('baseline inference keys do not match')
            deltas=[r['chamfer_l1']-vanilla[r['object_id']]['chamfer_l1'] for r in records]
            historical['vanilla']=dict(source_artifact=str(path),checkpoint_path=saved['baseline']['checkpoint_path'],
                                      metrics=saved['baseline']['metrics'],mean_delta=float(np.mean(deltas)),
                                      improved=int(np.sum(np.asarray(deltas)<0)))
    distributions={k:dict(median=float(np.median([r[k] for r in records])),std=float(np.std([r[k] for r in records])),
                          p10=float(np.quantile([r[k] for r in records],.1)),p90=float(np.quantile([r[k] for r in records],.9)))
                   for k in ('chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction','inference_seconds')}
    result=dict(experiment_id=config.experiment_id,checkpoint_step=selected_step,metric_distributions=distributions,
                checkpoint_path=str(run_dir/'checkpoints/best'/str(selected_step)),metrics=metrics,
                per_cloud=records,selected_examples=selected,sampling=stability,historical_comparisons=historical,
                source_distribution=config.source_distribution,source_sigma=config.source_sigma,
                geometry_checkpoint=config.geometry_checkpoint,geometry_checkpoint_sha256=config.geometry_checkpoint_sha256,
                patch_cache_path=config.patch.cache_path,test_evaluated=False,
                limitations='Historical comparisons change patch weighting, geometry conditioning, source and total exposure; primary controlled comparison is E2.1 vs E2.2.')
    write_json(run_dir/'validation_comparison.json',result);training_curves(run_dir)
    return result


def update_results_report():
    destination=ROOT/'docs/experiments/E2_results.md';destination.parent.mkdir(parents=True,exist_ok=True)
    with (destination.parent/'.E2_report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        lines=['# E2 cumulative results','',
               'Primary ablation: the same frozen geometry, decoder, targets, independent patch times and base Gaussian draws, transformed as standard noise (E2.1) or predicted-anchor-centered scaled noise (E2.2). Historical comparisons are exploratory. Official test data is excluded.','']
        comparisons={}
        for run in sorted((ROOT/'runs').glob('E2.*_patch_*')):
            if not (run/'config.json').exists():continue
            config=json.loads((run/'config.json').read_text())
            if config.get('model_name')!='patch_fm':continue
            records=[json.loads(s) for s in (run/'logs/metrics.jsonl').read_text().splitlines()] if (run/'logs/metrics.jsonl').exists() else []
            trains=[r for r in records if r.get('event')=='train']
            summary=json.loads((run/'summary.json').read_text()) if (run/'summary.json').exists() else None
            state=summary['status'] if summary else 'in progress / inspect launch monitor for process liveness'
            lines += [f'## {run.name}','',f'Status: **{state}**. Run: `{run}`.',
                      f'Last logged update: {trains[-1]["step"] if trains else 0}; source={config["source_distribution"]}; sigma={config["source_sigma"]}; cloud batch={config["batch_size"]}; K=8; M=256.',
                      f'Geometry checkpoint: `{config["geometry_checkpoint"]}`; SHA256 `{config["geometry_checkpoint_sha256"]}`.',
                      f'Resume if interrupted: `{sys_python()} scripts/train.py --resume {run} --gpu {2 if config["source_distribution"]=="standard" else 3}`.','']
            if summary:lines += ['Recorded final summary:','','```json',json.dumps(summary,indent=2),'```','']
            if (run/'validation_comparison.json').exists():
                result=json.loads((run/'validation_comparison.json').read_text());comparisons[config['source_distribution']]=result
                lines += [f'Selected checkpoint: `{result["checkpoint_path"]}`.',
                          f'100-car CD-L1 {result["metrics"]["chamfer_l1"]:.9f}; CD-L2 {result["metrics"]["chamfer_l2"]:.9f}; prediction-to-GT {result["metrics"]["prediction_to_target"]:.9f}; GT-to-prediction {result["metrics"]["target_to_prediction"]:.9f}.',
                          f'Complete per-object reconstruction, patch diagnostics, source/geometry identities and historical pairs: `{run/"validation_comparison.json"}`.',
                          f'All 100 full predicted clouds/anchors, two-angle strong/median/poor/section/patch-color figures and four-object three-seed stability artifacts: `{run/"evaluation"}`.','']
                lines += ['Patch diagnostics:','','```json',json.dumps({k:v for k,v in result['metrics'].items() if k.startswith('patch_')},indent=2),'```','']
                lines += ['Historical comparisons (exploratory):','','```json',json.dumps(result['historical_comparisons'],indent=2),'```','']
            else:lines += ['Final 100-car metrics: **NOT AVAILABLE**; no quality advantage is inferred from partial logs.','']
        if {'standard','anchor'} <= set(comparisons):
            a,b=comparisons['standard'],comparisons['anchor'];aa={r['object_id']:r for r in a['per_cloud']};bb={r['object_id']:r for r in b['per_cloud']}
            assert set(aa)==set(bb) and all(aa[k]['generation_key']==bb[k]['generation_key'] for k in aa)
            paired=[dict(object_id=k,standard=aa[k],anchor=bb[k],delta={m:bb[k][m]-aa[k][m] for m in ('chamfer_l1','chamfer_l2','prediction_to_target','target_to_prediction','inference_seconds')}) for k in aa]
            deltas=[r['delta']['chamfer_l1'] for r in paired]
            pair_path=ROOT/'runs/e2_shared/paired_validation_comparison.json'
            write_json(pair_path,dict(standard_checkpoint=a['checkpoint_path'],anchor_checkpoint=b['checkpoint_path'],per_object=paired,
                                      improved=sum(x<0 for x in deltas),regressed=sum(x>0 for x in deltas),ties=sum(x==0 for x in deltas),
                                      mean_cd_delta=statistics.mean(deltas),median_cd_delta=statistics.median(deltas)))
            lines += ['## Paired E2.2 versus E2.1','',f'Anchor source improves {sum(x<0 for x in deltas)}/{len(deltas)} objects and regresses {sum(x>0 for x in deltas)}; mean CD delta {statistics.mean(deltas):+.9f}; median delta {statistics.median(deltas):+.9f}.',f'Complete paired object and directional deltas: `{pair_path}`.','']
        lines += ['## Interpretation limits','',
                  'Functional local interactions and useful anchors do not prove improved reconstruction. One training seed, anchor errors, overlapping-target surface weighting and training exposure differ from historical experiments. The E2.1/E2.2 source ablation controls those factors; no individual benefit of patching or timestep sampling is established. Diversity under single-GT PCN evaluation does not prove coherent multimodal generation. Additional geometry/source/correspondence experiments require separate decisions and are not automatically launched.','']
        temporary=destination.with_suffix('.tmp');temporary.write_text('\n'.join(lines));temporary.replace(destination)


def sys_python():
    import sys
    return sys.executable
