"""Quick data/config/disk preflight, no model initialization or training."""
import os,json,shutil,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from .common import ROOT,ACTIVE,FLAGS,atomic,utc,launch_hashes

def main():
    from experiments.cis5180_16k.integrity import verify_sources
    from experiments.cis5180_16k.data import Data,read
    from experiments.cis5180_16k.engine import resolved_config
    count=verify_sources();base=read(ROOT/'experiments/cis5180_16k/defaults.json')
    base['fm'].update(horizon=60000,monitor_every=10000)
    base['rfnet'].update(horizon=120000,monitor_every=10000)
    assert base['cvae']['horizon']==60000 and base['xla_flags']==FLAGS
    data=Data(base,verify=True);data.attach_targets();assert len(data.pairs)==45416 and len(data.dataset.val_ids)==100
    stamp=datetime.datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S_%f')
    root=ROOT/'runs'/f'CIS5180_final_{stamp}';root.mkdir(exist_ok=False);(root/'configs').mkdir()
    hashes=launch_hashes()
    for kind,seeds in [('cvae',[0,1,2]),('fm',[0]),('rfnet',[0])]:
        for seed in seeds:
            config=resolved_config(base,kind,seed,'full',root/'coarse_seed0' if kind=='rfnet' else None)
            config['launch_source_hashes']=hashes;config['validation_updates']=([7500,15000,20000,30000,40000,50000,60000] if kind=='fm' else list(range(10000,config['horizon']+1,10000)))
            config['validation_seed']=2026;config['validation_cars']=100;config['checkpoint_every']=1000;config['early_stopping']=False
            atomic(root/'configs'/f'{kind}_seed{seed}.json',config)
    free=shutil.disk_usage(root).free;required=40*2**30
    assert free>required,f'Need40GiB free for retained checkpoints/cache; have{free/2**30:.1f}'
    manifest=dict(UTC=utc(),local_time=datetime.datetime.now(ZoneInfo('America/New_York')).isoformat(),root=str(root),launch_source_hashes=hashes,verified_kernel_sources=count,
        data_fingerprint=data.fingerprint,training_pairs=45416,validation_cars=100,free_disk_GiB=free/2**30,estimated_disk_reservation_GiB=40,
        routes=dict(cvae=dict(GPU=2,seeds=[0,1,2],updates_per_seed=60000,batch=4),fm_rfnet=dict(GPU=3,seeds=[0],FM_updates=60000,FM_batch=32,cache_trials=2,RFNet_updates=120000,RFNet_batch=4)),
        compiler_flags=FLAGS,checkpoint_every=1000,early_stopping=False,max_retries_per_stage=2,hard_failures_not_retried=True,
        best_FM_rule='Minimum scheduled full100car seed2026 CD-L1 vsFPS2048, eligible updates>=7500, earliest wins ties; select only after successful60000 budget completion',
        validation_reference=dict(cvae='GT16384',fm='FPS2048',rfnet='GT16384'),coverage_thresholds_native_units=[.01,.02],
        final_evaluation_noise_seeds=[2026,2027,2028],resume='Immutable complete Orbax checkpoint receipts; full optimizer/RNG/cursor restored; uncommitted checkpoint/cache writes excluded',
        initial_ETA_hours=dict(cvae_three_seeds=2.5,fm_seed0_training=2.62,two_trial_cache=1.62,RFNet_training=15.,fm_route_total_with_overhead=20.))
    atomic(root/'manifest.json',manifest);atomic(root/'training_plan.json',base)
    if ACTIVE.exists():
        raise RuntimeError(f'Active experiment pointer exists at{ACTIVE}; inspect before replacing')
    atomic(ACTIVE,dict(root=str(root),UTC=utc()));print(root,flush=True)

if __name__=='__main__':main()
