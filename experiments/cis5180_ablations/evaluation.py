"""Complete, resumable evaluation stages. GT is used only after predictions exist."""
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
from .common import read, atomic, digest, utc, stage_status
from .metrics import score, summarize, paired, proportions, variation
from .outputs import csv_write, export, load


def working(parent, name):
    parent = Path(parent); parent.mkdir(parents=True, exist_ok=True)
    final = parent/name
    if (final/'SUCCESS.json').is_file():
        return final, True
    if final.exists():
        final.rename(parent/f'{name}.incomplete.{time.time_ns()}')
    final.mkdir()
    return final, False


def validation_arrays(data):
    ids, partials, masks, padded, targets = [], [], [], [], []
    for i in range(100):
        p,m,g,obj=data.validation(i)
        ids.append(obj);partials.append(p[0,m[0]]);masks.append(m);padded.append(p);targets.append(g[0])
    assert ids == list(data.dataset.val_ids) and len(set(ids)) == 100
    return ids,partials,padded,masks,np.array(targets)


def load_reference(root, seed):
    from experiments.cis5180_16k.inference import load_run
    reference=read(Path(root)/'CVAE_references.json')[seed]
    assert digest(Path(reference['checkpoint'])/'receipt.json')==reference['receipt_sha256']
    model,opt,config,data,receipt=load_run(reference['run'],reference['checkpoint'])
    assert receipt['model_sha256']==reference['model_sha256']
    del opt
    return model,data,reference


def prior_experiment(root, route):
    import jax
    from experiments.cis5180_16k.models import sample
    from experiments.cis5180_16k.inference import key_for
    from experiments.cis5180_16k.engine import state_hash
    from .models import cvae_predict
    from .visuals import matched, PRESPECIFIED
    from src.flow3d.evaluation.metrics import chamfer_distance
    parent=Path(root)/'E1_prior_sampling';parent.mkdir(exist_ok=True)
    if (parent/'SUCCESS.json').is_file():return
    summaries=[]
    for seed in range(3):
        out,done=working(parent,f'seed{seed}')
        if done:summaries.append(read(out/'summary.json'));continue
        model,data,ref=load_reference(root,seed);before=state_hash(model)
        ids,partials,padded,masks,targets=validation_arrays(data)
        old=np.load(Path(root).parent/'CIS5180_CVAE16K_three_seed_evaluation_20261118_164430'/f'seed{seed}'/'prior_predictions.npy',mmap_mode='r')
        stochastic=np.lib.format.open_memmap(out/'stochastic.npy',mode='w+',dtype='f',shape=(100,16384,3))
        means=np.lib.format.open_memmap(out/'prior_mean.npy',mode='w+',dtype='f',shape=(100,16384,3))
        mc=np.lib.format.open_memmap(out/'MC16.npy',mode='w+',dtype='f',shape=(100,16,16384,3))
        rows=[];A=[];B=[];C=[];variance=[];draws=[2026+100000*(j+1) for j in range(16)]
        for i,obj in enumerate(ids):
            p,m=map(jax.device_put,(padded[i],masks[i]));key=key_for(2026,obj)[None]
            pred=np.asarray(sample(model,p,m,key))[0]
            assert np.array_equal(pred,old[i]),f'Audited stochastic replay mismatch seed{seed} object{obj}'
            stochastic[i]=pred
            ar=dict(training_seed=seed,inference_seed=2026,object_id=obj,view=0,mode='A_stochastic',**score(pred,targets[i],partials[i]));A.append(ar);rows.append(ar)
            mean=np.asarray(cvae_predict(model,p,m,key,mode='mean')[0])[0];means[i]=mean
            br=dict(training_seed=seed,inference_seed=None,object_id=obj,view=0,mode='B_prior_mean',**score(mean,targets[i],partials[i]));B.append(br);rows.append(br)
            car=[]
            for j,base_seed in enumerate(draws):
                xyz=np.asarray(sample(model,p,m,key_for(base_seed,obj)[None]))[0];mc[i,j]=xyz
                r=dict(training_seed=seed,inference_seed=base_seed,draw=j,object_id=obj,view=0,mode='C_MC',**score(xyz,targets[i],partials[i]))
                car.append(r);C.append(r);rows.append(r)
            variance.append(dict(object_id=obj,view=0,training_seed=seed,
                CD_L1_mean=float(np.mean([x['chamfer_l1'] for x in car])),CD_L1_SD=float(np.std([x['chamfer_l1'] for x in car],ddof=1)),
                CD_L2_SD=float(np.std([x['chamfer_l2'] for x in car],ddof=1)),
                **{name+'_SD':float(np.std([x[name] for x in car],ddof=1)) for name in
                   ['length','width','height','coverage_002','coverage_004','missing_coverage_002','missing_coverage_004']},
                draw0_to_draw1_CD_L1=chamfer_distance(np.asarray(mc[i,0]),np.asarray(mc[i,1]))['chamfer_l1'],
                draw0_to_draw1_indexed_RMS=float(np.sqrt(np.square(mc[i,0]-mc[i,1]).mean()))))
            if i%5==0:
                stochastic.flush();means.flush();mc.flush()
                stage_status(route,phase='E1_evaluation',training_seed=seed,completed_cars=i+1,total_cars=100)
                print('E1',seed,i+1,'/100',flush=True)
        assert state_hash(model)==before
        sa,sb,sc=map(summarize,(A,B,C));assert abs(sa['chamfer_l1']-ref['baseline_CD_L1'])<1e-12
        sc.update(n_objects=100,n_draws_per_object=16,n_predictions=1600)
        draw_summary=[dict(draw=j,inference_seed=s,**summarize([r for r in C if r['draw']==j])) for j,s in enumerate(draws)]
        result=dict(training_seed=seed,checkpoint=ref,stochastic=sa,prior_mean=sb,MC_expected=sc,
            MC_inference_seeds=draws,MC_draw_cohort_CD_L1_SD=float(np.std([r['chamfer_l1'] for r in draw_summary],ddof=1)),
            mean_within_car_MC_CD_L1_SD=float(np.mean([r['CD_L1_SD'] for r in variance])),
            prior_mean_minus_stochastic=paired([b['chamfer_l1']-a['chamfer_l1'] for a,b in zip(A,B)]),
            MC_car_mean_minus_stochastic=paired([v['CD_L1_mean']-a['chamfer_l1'] for a,v in zip(A,variance)]),
            audited_replay_all100_bitwise=True,posterior_used=False,GT_used_for_inference=False,no_best_of_K=True,
            interpretation='Latent response and point-set/coverage variation do not alone establish structural alternatives; inspect matched samples.')
        for name,rs in [('per_object.csv',rows),('per_car_MC_variation.csv',variance),('per_draw_summary.csv',draw_summary)]:csv_write(out/name,rs)
        atomic(out/'per_object.json',rows);atomic(out/'summary.json',result)
        matched(out/'figures',ids,partials,targets,{'Stochastic 2026':stochastic,'Prior mean':means,'MC draw 0':mc[:,0],'MC draw 1':mc[:,1]},
                [r['chamfer_l1'] for r in A],selected=[(i,'prespecified existing eight-car cohort') for i in PRESPECIFIED])
        stochastic.flush();means.flush();mc.flush()
        atomic(out/'SUCCESS.json',dict(UTC=utc(),n_objects=100,MC_draws_per_object=16,training_seed=seed))
        summaries.append(result);del model,data,stochastic,means,mc;gc.collect()
    family={name:dict(mean_CD_L1=float(np.mean([s[name]['chamfer_l1'] for s in summaries])),
                     training_seed_sample_SD=float(np.std([s[name]['chamfer_l1'] for s in summaries],ddof=1)))
            for name in ['stochastic','prior_mean','MC_expected']}
    atomic(parent/'summary.json',dict(seeds=summaries,family=family,
        variance_policy='Training-seed sample SD is separate from within-car inference-draw SD and per-draw cohort SD.'))
    atomic(parent/'SUCCESS.json',dict(UTC=utc(),completed_training_seeds=[0,1,2],audited_predictions_replayed=300))


def conditioning_experiment(root,route):
    import jax
    from experiments.cis5180_16k.models import sample
    from experiments.cis5180_16k.inference import key_for
    from experiments.cis5180_16k.engine import state_hash
    from src.flow3d.evaluation.metrics import chamfer_distance
    from .models import cvae_predict
    from .visuals import matched,PRESPECIFIED
    parent=Path(root)/'E3_conditioning';parent.mkdir(exist_ok=True)
    if (parent/'SUCCESS.json').is_file():return
    assert (Path(root)/'E1_prior_sampling/SUCCESS.json').is_file()
    rng=np.random.default_rng(5180)
    while True:
        permutation=rng.permutation(100)
        if np.all(permutation!=np.arange(100)):break
    atomic(parent/'derangement.json',dict(seed=5180,indices=permutation.tolist(),no_self_matches=True))
    results=[]
    for seed in range(3):
        out,done=working(parent,f'seed{seed}')
        if done:results.append(read(out/'summary.json'));continue
        model,data,ref=load_reference(root,seed);before=state_hash(model)
        ids,partials,padded,masks,targets=validation_arrays(data)
        normal=np.load(Path(root)/'E1_prior_sampling'/f'seed{seed}'/'stochastic.npy',mmap_mode='r')
        shuffled=np.lib.format.open_memmap(out/'shuffled.npy',mode='w+',dtype='f',shape=(100,16384,3))
        fixed=np.lib.format.open_memmap(out/'fixed_epsilon.npy',mode='w+',dtype='f',shape=(100,16384,3))
        rows=[];features=[];mus=[];stds=[];A=[];B=[];D=[];responses=[]
        for i,obj in enumerate(ids):
            j=int(permutation[i]);p,m=map(jax.device_put,(padded[j],masks[j]))
            pred=np.asarray(sample(model,p,m,key_for(2026,obj)[None]))[0];shuffled[i]=pred
            # Same original-object epsilon in A/B; only conditioning and its mask are replaced.
            p,m=map(jax.device_put,(padded[i],masks[i]))
            xyz,c,mu,std=cvae_predict(model,p,m,jax.random.PRNGKey(2026)[None],mode='sample')
            fixed[i]=np.asarray(xyz)[0];features.append(np.asarray(c)[0]);mus.append(np.asarray(mu)[0]);stds.append(np.asarray(std)[0])
            for mode,cloud,source,noise,rs in [('A_normal',normal[i],obj,'object_hash_fold_in_2026',A),
                    ('B_shuffled',pred,ids[j],'original_target_object_hash_fold_in_2026',B),
                    ('D_fixed_epsilon',fixed[i],obj,'same_PRNGKey_2026_for_every_car',D)]:
                r=dict(training_seed=seed,mode=mode,object_id=obj,conditioning_object_id=source,view=0,
                       inference_seed=2026,noise_policy=noise,**score(cloud,targets[i],partials[i]))
                rows.append(r);rs.append(r)
            responses.append(dict(object_id=obj,conditioning_object_id=ids[j],
                normal_to_shuffled_CD_L1=chamfer_distance(np.asarray(normal[i]),pred)['chamfer_l1'],
                indexed_RMS=float(np.sqrt(np.square(normal[i]-pred).mean()))))
            if i%10==0:
                stage_status(route,phase='E3_evaluation',training_seed=seed,completed_cars=i+1,total_cars=100)
                print('E3',seed,i+1,'/100',flush=True)
        features=np.array(features);mus=np.array(mus);stds=np.array(stds)
        for i,r in enumerate(responses):
            j=int(permutation[i]);r.update(condition_feature_RMS=float(np.sqrt(np.square(features[i]-features[j]).mean())),
                prior_mu_RMS=float(np.sqrt(np.square(mus[i]-mus[j]).mean())),prior_std_RMS=float(np.sqrt(np.square(stds[i]-stds[j]).mean())))
        pairs=[(i,i+1) for i in range(0,100,2)]
        geometry=[dict(object_a=ids[i],object_b=ids[j],fixed_epsilon_output_CD_L1=chamfer_distance(np.asarray(fixed[i]),np.asarray(fixed[j]))['chamfer_l1'],
                       GT_CD_L1=chamfer_distance(targets[i],targets[j])['chamfer_l1']) for i,j in pairs]
        # Both the prepared manifest and released val partial directories are checked, never test geometry.
        val_pairs=data.dataset.pairs['val'];views=sorted({int(p['view']) for p in val_pairs})
        raw=Path(ref['run']).parents[1].parents[0]/'data/pcn/raw/val/partial'
        raw_views={obj:sorted(p.stem for p in (raw/obj).glob('*.pcd')) for obj in ids}
        extra=any(any(v!='00' for v in values) for values in raw_views.values())
        # Frozen released dataset has only view 0. Fail rather than silently skip if provenance changes.
        assert views==[0] and not extra,'Additional released views appeared; require an explicit alternate-view protocol.'
        result=dict(training_seed=seed,checkpoint=ref,normal=summarize(A),shuffled_negative_control=summarize(B),fixed_epsilon=summarize(D),
            shuffled_minus_normal=paired([b['chamfer_l1']-a['chamfer_l1'] for a,b in zip(A,B)]),
            variation_normal=variation(normal,targets),variation_fixed_epsilon=variation(fixed,targets),
            variation_shuffled_vs_original_GT=variation(shuffled,targets),
            alternate_views=dict(status='SKIPPED',reason='Released validation has only view 0; no pseudo-views or test data used.',prepared_views=views,raw_views_by_object=raw_views),
            mean_fixed_epsilon_between_car_CD_L1=float(np.mean([r['fixed_epsilon_output_CD_L1'] for r in geometry])),
            mean_GT_between_car_CD_L1=float(np.mean([r['GT_CD_L1'] for r in geometry])),
            caveat='Shuffled-input degradation demonstrates dependence, not correct missing-part semantics. Proportion compression and modest MC variation may still indicate average-shape bias.')
        assert state_hash(model)==before
        np.savez(out/'conditioning_features_and_prior.npz',condition=features,prior_mu=mus,prior_std=stds,
                 common_epsilon=np.asarray(jax.random.normal(jax.random.PRNGKey(2026),(64,))))
        csv_write(out/'per_object.csv',rows);csv_write(out/'conditioning_response.csv',responses);csv_write(out/'fixed_noise_pairs.csv',geometry)
        atomic(out/'per_object.json',rows);atomic(out/'summary.json',result)
        matched(out/'figures',ids,partials,targets,{'Normal':normal,'Shuffled input (negative control)':shuffled,'Fixed epsilon':fixed},
                [r['chamfer_l1'] for r in A],selected=[(i,'prespecified existing eight-car cohort') for i in PRESPECIFIED])
        shuffled.flush();fixed.flush();atomic(out/'SUCCESS.json',dict(UTC=utc(),n_objects=100,training_seed=seed))
        results.append(result);del model,data,shuffled,fixed;gc.collect()
    atomic(parent/'summary.json',dict(seeds=results,derangement=permutation.tolist(),no_GT_in_inference=True))
    atomic(parent/'SUCCESS.json',dict(UTC=utc(),completed_training_seeds=[0,1,2]))


def det_validation(model,data,config,run,route,*,export_records=False):
    import jax
    from .models import predict
    from experiments.cis5180_16k.engine import state_hash
    step=int(model.updates[...]);parent=Path(run)/'validation'
    out=parent/f'update_{step:08d}'
    if (out/'SUCCESS.json').is_file():
        summary=read(out/'summary.json')
    else:
        out,_=working(parent,f'update_{step:08d}')
        before=state_hash(model);rows=[];clouds=[];latencies=[];start=time.monotonic()
        for i in range(100):
            p,m,g,obj=data.validation(i);p,m=map(jax.device_put,(p,m))
            if i==0:
                jax.block_until_ready(predict(model,p,m))
            t=time.monotonic();xyz=np.asarray(predict(model,p,m))[0];latencies.append(time.monotonic()-t)
            assert xyz.shape==(16384,3) and xyz.dtype==np.float32 and np.isfinite(xyz).all()
            row=dict(model='det_pcn16k',training_seed=config['seed'],inference_seed=None,
                     object_id=obj,view=0,checkpoint_update=step,**score(xyz,g[0],np.asarray(p)[0,np.asarray(m)[0]]))
            rows.append(row);clouds.append(xyz)
            if i%10==0:stage_status(route,phase='E2_validation',update=step,validation_cars=i+1)
        assert state_hash(model)==before
        np.save(out/'predictions.npy',np.array(clouds));atomic(out/'per_object.json',rows);csv_write(out/'per_object.csv',rows)
        summary=dict(summarize(rows),update=step,training_seed=config['seed'],inference_seed=None,
            mean_inference_seconds=float(np.mean(latencies)),inference_seconds_per_car=latencies,
            wall_seconds=time.monotonic()-start,output_points=16384,reference_points=16384,GT_used_for_inference=False)
        atomic(out/'summary.json',summary);atomic(out/'SUCCESS.json',dict(UTC=utc(),n_objects=100))
    if export_records:
        recordroot=Path(run)/'selected_predictions'
        if not (recordroot/'SUCCESS.json').is_file():
            if recordroot.exists():recordroot.rename(Path(run)/f'selected_predictions.incomplete.{time.time_ns()}')
            records=[];predictions=np.load(out/'predictions.npy',mmap_mode='r')
            receipt=read(Path(run)/'checkpoints'/f'update_{step:08d}'/'receipt.json')
            for i,obj in enumerate(data.dataset.val_ids):
                path=export(recordroot,predictions[i],model_name='det_pcn16k',training_seed=config['seed'],object_id=obj,
                    checkpoint=dict(id=f'det_pcn_seed{config["seed"]}_u{step:06d}',sha256=receipt['model_sha256']),
                    reproduction=dict(mode='deterministic',input_points=2048,output_points=16384,checkpoint_update=step))
                xyz,meta=load(path);assert np.array_equal(xyz,predictions[i]);assert meta['inference']['seed'] is None
                # Score reloaded canonical predictions with the unchanged shared evaluator.
                from src.flow3d.evaluation.metrics import chamfer_distance
                measured=chamfer_distance(xyz,data.dataset.ground_truth('val',obj))
                original=read(out/'per_object.json')[i]
                assert abs(measured['chamfer_l1']-original['chamfer_l1'])<1e-12
                records.append(str(path))
            atomic(recordroot/'SUCCESS.json',dict(UTC=utc(),n_objects=100,records=records,artifact_roundtrip_and_shared_metric_replay=True))
    return summary
