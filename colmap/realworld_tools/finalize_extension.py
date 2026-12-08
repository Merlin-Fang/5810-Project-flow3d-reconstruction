"""Preserve previous artifacts and report the two single-image experiments."""
import argparse,datetime,hashlib,json,shutil,subprocess
from pathlib import Path
from PIL import Image
import psutil

ROOT=Path(__file__).resolve().parents[2]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();out=a.root.resolve()
    report=out/'REPORT.md'
    if report.exists() or (out/'summary.json').exists():raise FileExistsError('Extension already finalized')
    before=json.loads((out/'preservation_before.json').read_text())
    allowed={str(ROOT/'colmap/phase2/tools/prepare_partial.py'),str(ROOT/'colmap/phase3_tools/render_compare.py')}
    preservation={path:dict(before=sha,after=digest(path),preserved=digest(path)==sha,authorized_code_extension=path in allowed) for path,sha in before.items()}
    assert all(r['preserved'] or r['authorized_code_extension'] for r in preservation.values())
    (out/'preservation_after.json').write_text(json.dumps(preservation,indent=2)+'\n')
    vehicles={}
    for key,name in [('usps','usps_IMG_7247'),('pickup','pickup_IMG_7263')]:
        v=out/name;s=json.loads((v/'completion/summary.json').read_text());assert s['status']=='completed' and s['checkpoints_and_inputs_unchanged']
        assert all(m['forward_calls']==1 and m['points']==16384 for m in s['models'].values())
        vehicles[key]=s
    assert vehicles['usps']['model_config']==vehicles['pickup']['model_config']
    combined=out/'combined_final';visual=json.loads((combined/'visualization.json').read_text());assert visual['rows']==3 and visual['columns']==5
    assert visual['same_scale_and_camera_within_each_row'] and not visual['independent_model_scaling']
    assert Image.open(combined/'realworld_three_vehicle_comparison.png').size==(6000,3150)
    assert Image.open(combined/'realworld_three_vehicle_comparison_large.png').size==(8000,4200)
    assert (combined/'realworld_three_vehicle_comparison.pdf').stat().st_size>0
    gpu=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
    snapshot=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_snapshot=gpu.stdout,compute_apps=apps.stdout,
        free_disk_bytes=shutil.disk_usage(out).free,available_host_memory_bytes=psutil.virtual_memory().available)
    (out/'final_host_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    resources={name:json.loads((out/name/'completion/resource_log.json').read_text()) for name in ['usps_IMG_7247','pickup_IMG_7263']}
    resources['extension_cpu_stages']={p.parent.name:json.loads(p.read_text()) for p in (out/'commands').glob('*/usage.json')}
    (out/'resource_log.json').write_text(json.dumps(resources,indent=2)+'\n')
    sources=[ROOT/'colmap/phase2/tools'/n for n in ['moge_pilot.py','inspect_moge.py','prepare_partial.py','geometry.py','safety.py']]
    sources+=[ROOT/'colmap/phase3_tools'/n for n in ['infer_one.py','render_compare.py']]+list(Path(__file__).parent.glob('*.py'))
    for src in sources:
        dest=out/'code_snapshot'/src.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    cfg=vehicles['usps']['model_config'];rel=out.relative_to(ROOT/'colmap').as_posix()
    lines=['# Pickup and USPS: single-image real-world completion','',
      'Completed USPS first, then pickup. Each uses exactly one specified photograph, one MoGe-2 Small call, and one fixed-seed KDE, CVAE and FM + RFNet call. Each completion contains **16,384 finite float32 XYZ points**. HONA results were reused without inference. These are qualitative generalization examples without ground truth.','',
      '[Combined PNG](combined_final/realworld_three_vehicle_comparison.png) · [8000-pixel PNG](combined_final/realworld_three_vehicle_comparison_large.png) · [PDF](combined_final/realworld_three_vehicle_comparison.pdf). Combined order: **HONA SUV → Pickup truck → USPS truck**; columns: photograph, input partial, KDE, CVAE, FM + RFNet.','',
      '**Images and preprocessing.** Both source photographs are 2048×1536, processed independently at 512×384. Only `colmap/ups_2048/IMG_7247.jpeg` and `colmap/pickup_2048/IMG_7263.jpeg` were used for new geometry. The first file is a **USPS** truck; output labels follow the corrected name. `name_correction.json` records relocation of the first completed MoGe job from its earlier UPS-named path.','',
      '| Vehicle | Raw valid foreground | After existing neighbor filter | Unique FPS input | Uniform scale | Native width prior |',
      '|---|---:|---:|---:|---:|---:|']
    for key,label in [('usps','USPS'),('pickup','Pickup')]:
        s=vehicles[key];f=s['foreground'];b=s['preprocessing']
        lines.append(f"| {label} | {f['raw_foreground_points']:,} | {f['clean_foreground_points']:,} | 2,048 | {b['scale']:.6f} | {b['priors']['full_width']:.6f} |")
    lines += ['',
      '- **USPS:** truck-only silhouette excludes adjacent vehicles, motorcycle, road, shadows and selected underbody gaps. Foreground retains the tall rectangular cargo wall. Native length **0.8800203** is the same length-unit convention as HONA; width is **0.8800203 × 2.5/8.5 = 0.258830**, from an explicit approximate box-truck dimension ratio. These are assumed ratios, not measured make/model dimensions. No passenger-car width or height was imposed. An unstable liftgate depth landmark was rejected before inference: the final rear-body landmark `[424,254]` is extended backward by **7.5%** of the body length, estimated from the photograph’s rear projection. The initial candidate remains under `usps_IMG_7247/partial/`; the fixed inference input is `usps_IMG_7247/partial_v2/`.','',
      '- **Pickup:** independent silhouette includes the visible bed interior and excludes the wooden pole, food truck, other vehicles, road and shadow. The masked stripe remains missing. The occluded front hub is estimated only for pose from the average 3D positions of visible rim samples `[419,270]` and `[458,270]`; no input points were synthesized. Width uses **0.8800203 × 2.05/5.9 = 0.305770**, an explicit approximate crew-cab-pickup ratio, not measured calibration.','',
      'Both use their own wheel/roof/contact/bumper landmarks, +X forward, +Y up and a proper right-handed rotation. Whole-length midpoint, roof/contact midpoint and inward half-width offset define the center. The observed side is negative Z for USPS and positive Z for pickup. Each transform is **one uniform similarity** with saved inverse; source aspect ratios are preserved. Two-pixel silhouette erosion, finite/positive-depth validity, the existing 8-neighbor median + 3 robust-sigma filter and lexicographic deterministic FPS are unchanged. Both masks are boolean `(1,2048)`, all true; partials are float32 `(1,2048,3)`. Sparse boundary/underbody fragments and monocular depth bias remain. Visual preprocessing reviews were saved before completion inference.','',
      '**Exact pretrained configuration.** Existing environments and local weights only; no package changes or downloads. MoGe code revision `925b8ed835a7a9cdb7578ba15c658a0afc969030`, `Ruicheng/moge-2-vits-normal` revision `26b477f41595707c5db6770294c0d1721e8ed4ed`, checkpoint `colmap/phase2/checkpoints/moge2_vits/model.pt`, SHA-256 `79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc`. The unchanged inference settings are **1200 tokens**, batch one, inference mode, official FP16 autocast, native SDPA, offline loading and 3 GiB PyTorch allocator cap.','',
      '- **KDE:** `baselines.kde.ObservationGaussianKDE` / `scott_observation_v1`, existing `ObservationCompletionAdapter`, Scott bandwidth on mask-True observations. CPU; no checkpoint.',
      f"- **CVAE:** `team_completion.load_cvae_predictor`, `{cfg['cvae']['checkpoint']}`, seed-0 selected **50K** bundle; weights SHA-256 `{cfg['cvae']['weights_sha256']}`.",
      '- **FM + RFNet:** `experiments.cis5180_16k.api.load_completion`, the same seed-0 selected **FM 50K → Euler50 → RFNet 120K ×8** pipeline.','',
      'Exact FM checkpoint: `'+cfg['fm_rfnet']['checkpoints']['Stage1']['path']+'`; model-state SHA-256 `'+cfg['fm_rfnet']['checkpoints']['Stage1']['model_sha256']+'`. RFNet checkpoint: `'+cfg['fm_rfnet']['checkpoints']['Stage2']['path']+'`; model-state SHA-256 `'+cfg['fm_rfnet']['checkpoints']['Stage2']['model_sha256']+'`.','',
      'Model choices, inference hyperparameters and key protocol match HONA; only input/output/cache paths and audit metadata differ. Seed **2026** was retained. No warm-ups, repeated draws, best-of-K, tuned model settings, output filtering or model-specific alignment. All three methods load the same saved input arrays; KDE’s existing adapter passes the valid observed rows. Learned state hashes and source/checkpoint/input integrity checks passed.','',
      '**Runtime and resources.** Times are the single cold inference call, including compilation/output transfer where applicable, not steady-state latency benchmarks. Wall/RSS include loading and export.','',
      '| Vehicle | Stage | Call seconds | Worker wall seconds | Peak GPU MiB | Peak host GiB |',
      '|---|---|---:|---:|---:|---:|']
    for key,label in [('usps','USPS'),('pickup','Pickup')]:
        s=vehicles[key];v=out/s['vehicle'];jobs=resources[s['vehicle']]['jobs'];moge_time=json.loads((v/'moge/inference_receipt.json').read_text())['inference_seconds']
        for name,display in [('moge','MoGe-2 Small'),('kde','KDE'),('cvae','CVAE'),('fm_rfnet','FM + RFNet')]:
            u=jobs[name];call=moge_time if name=='moge' else s['models'][name]['inference_seconds'];gpu='— (CPU)' if u['peak_gpu_mib'] is None else str(round(u['peak_gpu_mib']))
            host=max(u['peak_tree_rss_bytes'],u.get('child_max_rss_bytes',0))/1024**3
            lines.append(f"| {label} | {display} | {call:.4f} | {u['runtime_seconds']:.3f} | {gpu} | {host:.2f} |")
    lines += ['',
      'GPU 3 only, fresh occupancy/RAM/disk/quota preflights, sequential workloads, batch one, two-core affinity and two-thread numerical settings, existing process-group watchdog and bounded wall/CPU time. JAX preallocation is disabled and memory fraction remains **0.06**. **8 GiB RSS / 4096 MiB VRAM are sampled targets**, not hard memory ceilings; NVML polling is 50 ms. CPU analysis/render jobs additionally have an 8 GiB address-space limit. The later permission to use other GPUs was unnecessary. Full commands, preflights, traces and receipts are retained under each vehicle’s `commands/`; resource summaries and final host snapshot are saved at this root.','',
      '**Artifacts and figures.** For each vehicle, `moge/` holds the original photo, masks, raw point/depth/normal/intrinsics arrays, raw/clean foreground PLYs and UV correspondence. The selected `partial*/` holds landmarks/overlay, full processed points, unique source indices/UV/flat pixel indices, transform/inverse, native PLYs and model-compatible NPZ. `completion/` holds input/KDE/CVAE/FM+RFNet XYZ PLY and NPY files, summaries, hashes, model receipts and figures.','',
      '- [USPS row PNG](usps_IMG_7247/completion/figures/comparison_row_large.png) · [row PDF](usps_IMG_7247/completion/figures/comparison_row.pdf) · [three views PNG](usps_IMG_7247/completion/figures/comparison_three_views_large.png) · [three views PDF](usps_IMG_7247/completion/figures/comparison_three_views.pdf).',
      '- [Pickup row PNG](pickup_IMG_7263/completion/figures/comparison_row_large.png) · [row PDF](pickup_IMG_7263/completion/figures/comparison_row.pdf) · [three views PNG](pickup_IMG_7263/completion/figures/comparison_three_views_large.png) · [three views PDF](pickup_IMG_7263/completion/figures/comparison_three_views.pdf).','',
      'The inherited orthographic oblique camera `(20°, −55°)`, side `(0°, −90°)` and top `(90°, −90°)` views, `(X,Z,Y)` display/Y up, native-height viridis colors, typography and point styling match HONA. Every method within a vehicle shares native limits/origin and camera zoom; every projected point fits. The combined figure reuses saved high-resolution renders with an identical crop/resize for all four cloud panels in each row. Photographs are cropped to the vehicle with aspect ratio retained. Scale is common **within each row**; crop/zoom can differ between vehicles. No unfavorable cloud was suppressed.','',
      '**Qualitative observations.** '+json.loads((out/'qualitative_review.json').read_text())['observations']+' These are visual observations without ground-truth accuracy scores or a claim that FM + RFNet dominates CVAE.','',
      '**Code reuse and validation.** Three small extensions to existing tools: explicit source/mask inputs in `phase2/tools/moge_pilot.py`; per-vehicle specs, rear-extension and occluded-hub landmarks in `phase2/tools/prepare_partial.py`; extra three-view PNG/PDF exports in `phase3_tools/render_compare.py`. New `realworld_tools/` scripts only launch/configure/verify the existing stages, assemble saved renders and write this report. `phase3_tools/infer_one.py`, model implementations, pretrained settings and checkpoints are unchanged. Source snapshots are under `code_snapshot/`. All four PLY/array round-trips are exact; source-pixel membership, 2048 unique indices, uniform singular values and inverse round-trips pass. HONA artifacts and prior reports pass preservation hashes. No COLMAP, DA3, retraining, checkpoint modification, commit or push occurred.','']
    report.write_text('\n'.join(lines))
    summary=dict(status='completed',execution_order=['USPS truck','Pickup truck'],figure_order=['HONA SUV','Pickup truck','USPS truck'],
        source_images={key:s['source_image'] for key,s in vehicles.items()},vehicles={key:str(out/s['vehicle']/'completion/summary.json') for key,s in vehicles.items()},
        model_calls_per_vehicle=dict(kde=1,cvae=1,fm_rfnet=1),moge_calls_per_vehicle=1,hona_rerun=False,hona_artifacts_unchanged=True,
        report=str(report),combined_figure=str(combined/'realworld_three_vehicle_comparison.png'),qualitative_only=True,final_host_snapshot=snapshot)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'final_artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):digest(p) for p in [report,*combined.glob('*')] if p.is_file()},indent=2)+'\n')
    print(json.dumps(summary,indent=2))
