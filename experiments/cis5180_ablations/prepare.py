"""Snapshot isolated configs and freeze the protocol before preflight/full launch."""
import argparse
from pathlib import Path
import subprocess
from .common import DEFAULT,ROOT,read,atomic,digest,utc,verify_frozen


def prepare(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():verify_frozen(root);print(root);return
    assert not (root/'preflight').exists() and not (root/'E2_deterministic_pcn').exists()
    original=ROOT/'runs/CIS5180_final_20261118_020617_812125'
    protected=list((ROOT/'experiments/cis5180_16k').glob('*.py'))+list((ROOT/'experiments/cis5180_final').glob('*.py'))
    protected+=list((ROOT/'team_completion').glob('*.py'))+list((original/'configs').glob('*.json'))
    protected += [original/'manifest.json',original/'runtime_revision.json']
    dirty=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    protected += [ROOT/p for p in dirty]
    for seed in range(3):
        best=read(original/f'CIS5180_cvae_seed{seed}'/'best.json')
        protected += [Path(best['checkpoint']['path'])/'receipt.json',Path(best['checkpoint']['path'])/'state/_CHECKPOINT_METADATA']
    if not (root/'preservation_before.json').exists():
        atomic(root/'preservation_before.json',{str(p.relative_to(ROOT)):digest(p) for p in protected})
    else:
        old=read(root/'preservation_before.json')
        for name,sha in old.items():assert digest(ROOT/name)==sha,name
        old.update({str(p.relative_to(ROOT)):digest(p) for p in protected});atomic(root/'preservation_before.json',old)
    references=[]
    for seed,update in enumerate([50000,60000,60000]):
        run=original/f'CIS5180_cvae_seed{seed}';best=read(run/'best.json')
        assert best['checkpoint']['updates']==update and read(run/'SUCCESS.json')['completed_updates']==60000
        references.append(dict(seed=seed,run=str(run),checkpoint=best['checkpoint']['path'],update=update,
            model_sha256=best['checkpoint']['model_sha256'],receipt_sha256=digest(Path(best['checkpoint']['path'])/'receipt.json'),
            baseline_CD_L1=best['validation']['mean_CD_L1']))
    atomic(root/'CVAE_references.json',references)
    configs=root/'configs';configs.mkdir(exist_ok=True)
    base=read(original/'configs/cvae_seed0.json')
    for seed in range(3):
        config={k:v for k,v in base.items() if k not in ['latent','kl_weight','kl_warmup','dense_weight','launch_source_hashes']}
        config.update(model='det_pcn',seed=seed,purpose='full',deterministic_adapter=dict(kind='affine',input=1024,output=64),
                      objective='coarse_CD_L1+dense_CD_L1',checkpoint_selection='minimum scheduled100car fullGT16K CD-L1, earliest ties',
                      inference_seed=None)
        atomic(configs/f'det_seed{seed}.json',config)
    protocol=ROOT/'docs/experiments/CIS5180_CVAE_ablation_protocol.md'
    sources={str(p.relative_to(ROOT)):digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    snapshot=root/'source_snapshot'
    for name in sources:
        out=snapshot/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/name).read_bytes())
    (root/'frozen_protocol.md').write_bytes(protocol.read_bytes())
    atomic(root/'manifest.json',dict(UTC=utc(),root=str(root),protocol_sha256=digest(protocol),sources=sources,
        configs={str(p.relative_to(ROOT)):digest(p) for p in configs.glob('*.json')},
        GPUs=dict(GPU0='DET seed0',GPU1='DET seed1',GPU2='E1 then E3 then DET seed2'),excluded_GPU=3,
        CVAE_references=references,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        no_commit_or_push=True,early_stopping=False,training_seeds=[0,1,2],horizon=60000,batch=4))
    verify_frozen(root);print(root,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(DEFAULT));prepare(p.parse_args().root)
