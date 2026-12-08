"""Idempotent CPU collection: runs automatically when all requested stages succeed."""
import argparse
import fcntl
from pathlib import Path
import numpy as np
from .common import DEFAULT,ROOT,read,atomic,utc,run_dir
from .metrics import paired
from .outputs import csv_write


def collect(root):
    root=Path(root)
    with (root/'collection.lock').open('a+') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        output=root/'collection';output.mkdir(exist_ok=True)
        required=[root/'E1_prior_sampling/SUCCESS.json',root/'E3_conditioning/SUCCESS.json']+[run_dir(root,s)/'SUCCESS.json' for s in range(3)]
        if (output/'SUCCESS.json').exists():return
        pending=[str(p) for p in required if not p.exists()]
        if pending:
            atomic(output/'status.json',dict(UTC=utc(),state='PENDING',missing=pending));print('COLLECTION_PENDING',pending,flush=True);return
        E1=read(root/'E1_prior_sampling/summary.json');E3=read(root/'E3_conditioning/summary.json')
        per_seed=[];paired_rows=[];deltas=[];curves={}
        for seed in range(3):
            run=run_dir(root,seed);success=read(run/'SUCCESS.json');summary=read(run/'selected_evaluation.json')
            det=read(run/'validation'/f'update_{summary["update"]:08d}'/'per_object.json')
            cvae=[r for r in read(root/'E1_prior_sampling'/f'seed{seed}'/'per_object.json') if r['mode']=='A_stochastic']
            assert len(det)==len(cvae)==100
            delta=[]
            for a,b in zip(cvae,det):
                assert (a['object_id'],a['view'])==(b['object_id'],b['view'])
                difference=b['chamfer_l1']-a['chamfer_l1'];delta.append(difference)
                paired_rows.append(dict(training_seed=seed,object_id=a['object_id'],view=0,
                    CVAE_CD_L1=a['chamfer_l1'],DET_CD_L1=b['chamfer_l1'],DET_minus_CVAE=difference))
            deltas.append(delta);training_seconds=0.;curve={}
            for log in sorted(run.glob('metrics_attempt*.jsonl')):
                for line in log.read_text().splitlines():
                    r=__import__('json').loads(line);training_seconds+=r['end_to_end_seconds'];curve[r['step']]=r['loss']
            wall=sum(read(p)['elapsed_seconds'] for p in (root/f'GPU{seed}').glob('exit_*.json') if read(p)['stage']=='train')
            curves[seed]=curve
            per_seed.append(dict(training_seed=seed,selected_update=summary['update'],**{k:v for k,v in summary.items() if k not in ['training_seed','inference_seconds_per_car','update']},
                paired_DET_minus_CVAE=paired(delta),parameters=success['parameters'],logged_training_step_seconds=training_seconds,
                worker_wall_seconds_including_setup_validation_and_exports=wall))
        family={k:dict(mean=float(np.mean([s[k] for s in per_seed])),training_seed_sample_SD=float(np.std([s[k] for s in per_seed],ddof=1)))
                for k in ['chamfer_l1','median_CD_L1','chamfer_l2','prediction_to_target','target_to_prediction',
                          'coverage_002','coverage_004','missing_coverage_002','missing_coverage_004','mean_inference_seconds']}
        result=dict(UTC=utc(),state='COMPLETE',E2_seeds=per_seed,E2_family=family,
            paired_three_seed_car_mean_DET_minus_CVAE=paired(np.mean(deltas,axis=0)),E1=E1,E3=E3,
            caveat='Three independent training seeds, fixed development set. Different capacity and deterministic adapter remain confounds; inference-draw SD is not training-seed SD.')
        atomic(output/'summary.json',result);csv_write(output/'paired_per_car.csv',paired_rows)
        flat=[{k:v for k,v in s.items() if not isinstance(v,(dict,list))} for s in per_seed];csv_write(output/'per_seed.csv',flat)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for seed,curve in curves.items():
            steps=sorted(curve);block=[steps[i:i+100] for i in range(0,len(steps),100)]
            axes[0].plot([np.mean(b) for b in block],[np.mean([curve[i] for i in b]) for b in block],label=f'seed{seed}')
            history=sorted([read(p) for p in (run_dir(root,seed)/'validation').glob('update_*/summary.json')],key=lambda x:x['update'])
            axes[1].plot([x['update'] for x in history],[x['chamfer_l1'] for x in history],marker='o',label=f'seed{seed}')
        axes[0].set(title='DET coarse+dense training loss',xlabel='Optimizer update');axes[1].set(title='100-car fullGT16K validation CD-L1',xlabel='Optimizer update')
        for ax in axes:ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(output/'learning_curves.png',dpi=160);plt.close(fig)
        # Fixed seed 0 is the predeclared display seed, never the numerically best seed.
        from team_completion.evaluation import load_development_data
        from .visuals import matched
        data=load_development_data(ROOT/'data/pcn/processed/cars_official_v1');ids=list(data.val_ids)
        partials=[data.example('val',obj,view=0).observation for obj in ids]
        targets=np.array([data.ground_truth('val',obj) for obj in ids])
        methods={'CVAE seed0':np.load(root/'E1_prior_sampling/seed0/stochastic.npy',mmap_mode='r')}
        for seed,s in enumerate(per_seed):methods[f'DET seed{seed}']=np.load(run_dir(root,seed)/'validation'/f'update_{s["selected_update"]:08d}'/'predictions.npy',mmap_mode='r')
        scores=np.mean([[r['DET_CD_L1'] for r in paired_rows if r['training_seed']==seed] for seed in range(3)],axis=0)
        matched(output/'figures',ids,partials,targets,methods,scores)
        rows='\n'.join(f"| {s['training_seed']} | {s['selected_update']:,} | {s['chamfer_l1']:.9f} | {s['median_CD_L1']:.9f} | {s['chamfer_l2']:.9f} | {s['paired_DET_minus_CVAE']['mean']:+.9f} |" for s in per_seed)
        e1='\n'.join(f"| {name} | {r['mean_CD_L1']:.9f} ± {r['training_seed_sample_SD']:.9f} |" for name,r in E1['family'].items())
        e3='\n'.join(f"| {r['training_seed']} | {r['normal']['chamfer_l1']:.9f} | {r['shuffled_negative_control']['chamfer_l1']:.9f} | {r['shuffled_minus_normal']['mean']:+.9f} |" for r in E3['seeds'])
        md=f'''# PCN-CVAE ablation results

Completed {utc()}. [Frozen protocol](CIS5180_CVAE_ablation_protocol.md).
All three independent DET seeds completed 60K×B4; no best-training-seed selection.

| DET seed | Selected update | Mean CD-L1 | Median CD-L1 | Mean CD-L2 | Paired DET−CVAE |
|---:|---:|---:|---:|---:|---:|
{rows}

DET family CD-L1: **{family['chamfer_l1']['mean']:.9f} ± {family['chamfer_l1']['training_seed_sample_SD']:.9f}** (sample SD across training seeds).
Full directional/coverage/missing-region/latency/cost/parameter metrics and paired-car intervals are in [summary JSON](../../runs/{root.name}/collection/summary.json) and [per-car CSV](../../runs/{root.name}/collection/paired_per_car.csv).

| E1 policy | Three-training-seed mean ± sample SD CD-L1 |
|---|---:|
{e1}

All 300 stochastic predictions replayed bit for bit. MC expected scores average all 16 draws per car, with no GT selection. Per-draw distributions, per-car geometric/coverage SDs, and paired mean-inference deltas are retained separately from training-seed SD.

| E3 seed | Normal CD-L1 | Shuffled-input CD-L1 | Paired shuffled−normal |
|---:|---:|---:|---:|
{e3}

Shuffled inputs are deliberately invalid completions for the original GT; degradation demonstrates input dependence, not correct semantics. Fixed-epsilon proportions, GT correlations, across-car variance and conditional features are retained. Released validation has only view0; alternate-view analysis was skipped without synthetic/test views.

The deterministic adapter and unequal parameter counts remain explicit confounds. Numerical superiority of one variant would support this controlled PCN comparison, not a universal causal claim about generative families. Modest sample variation does not establish semantic multimodality; contact sheets require visual interpretation.

[Learning curves](../../runs/{root.name}/collection/learning_curves.png), [matched figures and selection reasons](../../runs/{root.name}/collection/figures/), [E1 figures](../../runs/{root.name}/E1_prior_sampling/seed0/figures/), [E3 negative controls](../../runs/{root.name}/E3_conditioning/seed0/figures/).
'''
        report=ROOT/'docs/experiments/CIS5180_CVAE_ablation_results.md';tmp=report.with_suffix('.tmp');tmp.write_text(md);tmp.replace(report)
        atomic(output/'SUCCESS.json',dict(UTC=utc(),completed_seeds=[0,1,2],report=str(report)))
        atomic(output/'status.json',dict(UTC=utc(),state='COMPLETE'))
        print('COLLECTION_COMPLETE',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(DEFAULT));collect(p.parse_args().root)
