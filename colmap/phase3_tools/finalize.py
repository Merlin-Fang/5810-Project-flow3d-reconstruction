"""Verify exported arrays/PLYs, preservation, and record the qualitative report."""
import argparse,hashlib,json,shutil,subprocess,datetime
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_xyz_ply(path):
    with path.open('rb') as f:
        header=b''
        while not header.endswith(b'end_header\n'):header+=f.readline()
        count=int(next(line.split()[-1] for line in header.splitlines() if line.startswith(b'element vertex')))
        a=np.frombuffer(f.read(),dtype='<f4').reshape(count,3)
    return a


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run.resolve()
    if (run/'summary.json').exists():raise FileExistsError('Summary already exists')
    report=ROOT/'colmap/PHASE3_MODEL_COMPARE.md'
    if report.exists():raise FileExistsError(report)
    cfg=json.loads((run/'config.json').read_text());resources={};models={}
    for name in ['kde','cvae','fm_rfnet']:
        receipt=json.loads((run/(name+'_receipt.json')).read_text());assert receipt['status']=='completed' and receipt['forward_calls']==1
        assert receipt['forbidden_data_accesses']==[]
        assert receipt['source_script_sha256']==digest(Path(__file__).with_name('infer_one.py'))
        if name!='kde':assert receipt['model_states_unchanged']
        xyz=np.load(run/(name+'_output.npy'),allow_pickle=False);assert xyz.shape==(16384,3) and xyz.dtype==np.float32 and np.isfinite(xyz).all()
        np.testing.assert_array_equal(read_xyz_ply(run/(name+'_output.ply')),xyz)
        u=json.loads((run/'commands'/name/'usage.json').read_text());resources[name]=u
        assert u['returncode']==0 and u['stop_reason'] is None and u['cpu_affinity']==[0,1]
        models[name]=dict(entrypoint=receipt['entrypoint'],output_points=len(xyz),inference_seconds=receipt['inference_seconds'],
            model_load_seconds=receipt['model_load_seconds'],worker_wall_seconds=u['runtime_seconds'],peak_gpu_mib=u['peak_gpu_mib'],
            peak_host_bytes=max(u['peak_tree_rss_bytes'],u.get('child_max_rss_bytes',0)),output_sha256=receipt['output_sha256'],
            mask_handling=receipt['mask_handling'],forward_calls=receipt['forward_calls'])
    source=np.load(run/'input_arrays.npz');np.testing.assert_array_equal(read_xyz_ply(run/'input_partial.ply'),source['partial'][source['mask']])
    assert digest(cfg['input'])==cfg['input_sha256'] and digest(run/'input_arrays.npz')==cfg['input_sha256']
    preservation={p:digest(p)==h for p,h in cfg['preservation'].items()};assert all(preservation.values())
    figures=run/'figures'
    visualization=json.loads((figures/'visualization.json').read_text());assert visualization['main_figure_rows']==1 and visualization['main_figure_panels']==4
    assert visualization['all_projected_points_inside_panel']
    for lower,upper in visualization['projected_panel_bounds_fraction']:
        assert min(lower)>=.035 and max(upper)<=.965
    for name in ['comparison_row.png','comparison_row_large.png','comparison_row.pdf','comparison_three_views.png']:assert (figures/name).stat().st_size>0
    from PIL import Image
    png_sizes={name:list(Image.open(figures/name).size) for name in ['comparison_row.png','comparison_row_large.png','comparison_three_views.png']}
    assert png_sizes['comparison_row.png']==[3200,940] and png_sizes['comparison_row_large.png']==[6400,1880]
    gpu=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
    final_host=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_snapshot=gpu.stdout,compute_apps=apps.stdout)
    (run/'final_host_snapshot.json').write_text(json.dumps(final_host,indent=2)+'\n')
    for stage in ['render','render_presentation','render_final']:
        resources[stage]=json.loads((run/'commands'/stage/'usage.json').read_text())
    summary=dict(status='completed',evaluation=cfg['evaluation'],input=cfg['input'],input_sha256=cfg['input_sha256'],input_points=int(source['mask'].sum()),
        preprocessing_transform_unchanged=True,models=models,checkpoint_provenance=cfg['models'],seed=cfg['seed'],key_policy=cfg['key_policy'],
        inference_calls_per_model=1,no_warmup_or_sample_selection=True,visualization=visualization,figure_pixel_sizes=png_sizes,
        final_figure_directory='figures',final_host_snapshot=final_host,
        model_and_source_files_unchanged=True,preservation_checks=preservation,ply_array_roundtrips='exact for all four point clouds',
        no_GT_access_during_inference=True,no_training=True,no_postprocessing_of_outputs=True,
        warnings=['Real-world qualitative single-image MoGe observation, not ground truth or a PCN benchmark',
                  'Phase 2 uniform similarity and width-prior hidden-side centering retained; no pose/scale tuning to generated results',
                  'One cold inference call per model includes JIT compilation; timings are not warm latency benchmarks',
                  'KDE samples the observed-point density and is not expected to infer hidden geometry'])
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (run/'resource_log.json').write_text(json.dumps(dict(monitored_budgets=dict(host_rss_gib=8,gpu_vram_mib=4096,hard_memory_limits=False),jobs=resources),indent=2)+'\n')
    for src in Path(__file__).parent.glob('*.py'):
        dest=run/'scripts'/src.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(src,dest)
    rel=run.relative_to(ROOT/'colmap').as_posix()
    lines=['# Real-world three-model qualitative comparison — 4 December 2026','',
      f'Completed one fixed-seed inference call per model on the reviewed MoGe partial. All three produced 16,384 finite float32 XYZ points. [Main row]({rel}/figures/comparison_row.png), [large PNG]({rel}/figures/comparison_row_large.png), [PDF]({rel}/figures/comparison_row.pdf), [three-view companion]({rel}/figures/comparison_three_views.png).','',
      '**Input.** `colmap/phase2/partial_moge_7279_review_v2/model_input.npz`: float32 `(1,2048,3)`, bool `(1,2048)`, 2048 valid observations. Source SHA-256 `'+cfg['input_sha256']+'`. The Phase 2 transform and mask were preserved exactly: +X forward, +Y up, uniform similarity, hidden-side centering from the documented width prior. No normalization/alignment was added.','',
      '**Authoritative implementations and checkpoints.**','',
      '- **KDE:** `baselines.kde.ObservationGaussianKDE` (`scott_observation_v1`) through `team_completion.adapters.ObservationCompletionAdapter`; the completed project baseline from `baselines/README.md`, not the API format mock. It fits only mask-True observations with Scott bandwidth; no checkpoint or GT is used.',
      '- **CVAE:** `team_completion.load_cvae_predictor`, published inference-only seed-0 / selected 50K bundle `/scratch/cis5180-team-merlinf/cvae16k_seed0_u050000`. This is the documented preferred reference, not the later 60K endpoint or an arbitrary seed. Weight SHA-256 `d06df63798d521881d856b2582bd5e42aa2aaec063e3c1445cb7f5751cb6ecd1`.',
      '- **FM + RFNet:** `experiments.cis5180_16k.api.load_completion(RFNET_RUN)`, seed-0 selected FM **50K**, Euler50, paired RFNet **120K**, 8× to 16K. This completed pipeline is documented in `docs/experiments/CIS5180_FM_RFNet16K_final_evaluation.md`; it supersedes older handoff text saying RFNet was incomplete. No model substitution was made.','',
      'FM model-state SHA-256 `5cae56f0e1263ac36ce372b7277c3fd55265949e807d6b242d27cea80af43c1e`; RFNet model-state SHA-256 `845aace6252774e331ebe7efd17e9609a979c01c160a51e7acb5e8fde50de2c9`. Both checkpoints are under `runs/CIS5180_final_20261118_020617_812125/`, respectively `CIS5180_fm_seed0/checkpoints/update_00050000` and `CIS5180_rfnet_seed0/checkpoints/update_00120000`. Exact identities/config/cache lineage are in the saved config and model receipts. Source manifest/config hashes passed before loading; restored state hashes passed, and learned model states were unchanged after inference.','',
      '**Execution.** Existing `flax-nnx` environment only; no package installation or environment modification. GPU 3 was idle and explicitly authorized. Jobs ran sequentially in separate processes at B1, through the unchanged Phase 1/2 watchdog, two-core affinity and two-thread numerical settings. CPU KDE uses no GPU. JAX uses `XLA_PYTHON_CLIENT_PREALLOCATE=false`, memory fraction **0.06**, UUID visibility for GPU 3, repository deterministic XLA flags and float32 inference; no AMP. Original sampled 8 GiB RSS / 4 GiB VRAM targets were retained, with bounded 900-second jobs and owned-process-group cleanup. These are monitored targets, not hard memory ceilings.','',
      'Seed **2026** is passed directly to the single-object NumPy/JAX entrypoints; no fake PCN object ID is assigned. Exactly one prediction call occurs per model: no warm-up, replay, best-of-K, post-hoc selection or separate FM coarse inference. FM Euler50 is the standard internal sampler within its single completion call.','',
      '| Model | Output points | One cold call, seconds | Load, seconds | Worker wall, seconds | Peak GPU MiB | Peak host GiB |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for key,label in [('kde','KDE'),('cvae','CVAE'),('fm_rfnet','FM + RFNet')]:
        m=models[key];gpu='— (CPU)' if m['peak_gpu_mib'] is None else str(round(m['peak_gpu_mib']))
        lines.append(f"| {label} | {m['output_points']:,} | {m['inference_seconds']:.4f} | {m['model_load_seconds']:.3f} | {m['worker_wall_seconds']:.3f} | {gpu} | {m['peak_host_bytes']/1024**3:.2f} |")
    lines += ['',
      'Cold-call times include JIT compilation and output transfer where applicable and are not presentation-ready claims of steady-state model latency. NVML samples every 50 ms; brief peaks can be missed. Each command, preflight and sampled trace is preserved in `commands/`; `resource_log.json` includes full receipts.','',
      '**Masks and geometry.** KDE uses only valid `(N,3)` points through the existing adapter, with its documented covariance handling recorded in `kde_receipt.json`. CVAE and FM receive the original `(B,2048,3)` partial and boolean mask unchanged. This input has no padded rows. No output was filtered, resampled, recentered, rescaled or aligned.','',
      '**Figures.** Exactly four panels in the main row: Input partial → KDE → CVAE → FM + RFNet. Every panel uses the same symmetric native limits including every point, common origin, orthographic camera `(elevation=20°, azimuth=−55°)`, display axes `(X,Z,Y)` with native Y up, shared height colors and marker size. One common camera zoom keeps every projected point inside its panel with a margin. No per-model scaling or display-point subsampling. Final figures and their settings are under `figures/`; earlier render drafts were retained without overwriting them. Sizes, limits and projected bounds are recorded in `figures/visualization.json` and `summary.json`.','',
      f'**Artifacts:** [{rel}/]({rel}/). `input_partial.ply`, `kde_output.ply`, `cvae_output.ply`, `fm_rfnet_output.ply`; corresponding `.npy` files; byte-identical `input_arrays.npz`; `summary.json`, `resource_log.json`, config/model receipts and script snapshots. Saved commands reference the original `colmap/phase3_tools/` entrypoints. PLY/array round-trips are exact. `final_host_snapshot.json` records GPU status after all model processes exited.','',
      '**Interpretation.** In the shared view, KDE spreads density around the observed shell; CVAE and FM + RFNet generate fuller vehicle-shaped volumes. CVAE appears smoother and rounder, while FM + RFNet has more visible roof/window structure. These are visual observations only. This is one real-world qualitative example from a monocular estimated visible shell, not ground truth, held-out evaluation or benchmark-quality evidence. SUV shape, monocular depth and prior-based center/scale differ from training conditions. KDE is a density baseline and does not reconstruct hidden surfaces. No Chamfer score was calculated. No training, checkpoint changes, commit or push occurred.','']
    report.write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed',output=str(run),models=models,figures=png_sizes),indent=2))


if __name__=='__main__':main()
