"""Report three new viewpoint cases and verify preservation of earlier results."""
import argparse,datetime,hashlib,json,shutil,subprocess
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();out=a.root.resolve()
    if (out/'REPORT.md').exists() or (out/'summary.json').exists():raise FileExistsError('Run already finalized')
    assignments=json.loads((out/'gpu_assignment.json').read_text());preservation=json.loads((out/'preservation_before.json').read_text())
    checks={p:digest(p)==sha for p,sha in preservation.items()};assert all(checks.values())
    cases=[('hona','hona_IMG_7285','HONA near front'),('pickup','pickup_IMG_7258','Pickup rear quarter'),('usps','usps_IMG_7249','USPS front quarter')]
    results={};resources={};assessments={}
    for key,folder,label in cases:
        v=out/folder;s=json.loads((v/'completion/summary.json').read_text());cfg=json.loads((v/'completion/config.json').read_text())
        assert s['status']=='completed' and s['input_points']==2048 and s['input_unique_observations'] and s['uniform_similarity_verified']
        assert s['checkpoints_and_inputs_unchanged'] and s['exact_source_pixel_correspondence_verified']
        assert s['pipeline_gpu_uuid']==assignments['assignments'][key]['gpu_uuid']
        assert s['source_image']==assignments['assignments'][key]['image']
        assert all(m['forward_calls']==1 and m['points']==16384 for m in s['models'].values())
        results[key]=s;resources[key]=json.loads((v/'completion/resource_log.json').read_text())
        assessments[key]=json.loads((v/'viewpoint_assessment.json').read_text())
        for name in ['comparison_row.png','comparison_row_large.png','comparison_row.pdf','comparison_three_views.png','comparison_three_views_large.png','comparison_three_views.pdf']:
            assert (v/'completion/figures'/name).stat().st_size>0
    assert results['hona']['model_config']==results['pickup']['model_config']==results['usps']['model_config']
    figures=out/'combined';visual=json.loads((figures/'visualization.json').read_text());assert visual['rows']==6 and visual['columns']==5
    assert visual['same_scale_and_camera_within_each_row'] and not visual['independent_model_scaling']
    figure_sizes={p.name:list(Image.open(p).size) for p in figures.glob('*.png')}
    assert figure_sizes['realworld_six_case_comparison.png'][0]==6000 and figure_sizes['realworld_six_case_comparison_large.png'][0]==8000
    assert (figures/'realworld_six_case_comparison.pdf').stat().st_size>0
    gpu=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
    snapshot=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_snapshot=gpu.stdout,compute_apps=apps.stdout,free_disk_bytes=shutil.disk_usage(out).free)
    (out/'final_host_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    (out/'preservation_after.json').write_text(json.dumps(checks,indent=2)+'\n')
    (out/'resource_log.json').write_text(json.dumps(resources,indent=2)+'\n')
    cfg=results['hona']['model_config'];cvae=cfg['cvae'];fm=cfg['fm_rfnet']['checkpoints']
    lines=['# Real-world completion: three additional viewpoints','',
      'Completed three independent single-image pipelines in parallel: **USPS on GPU 1, pickup on GPU 2, HONA on GPU 3**. Every case produced one 2,048-point observed partial and exactly one **16,384-point** output from KDE, CVAE and FM + RFNet. Earlier side-view outputs were reused; no previous case was rerun.','',
      '[Six-case PNG](combined/realworld_six_case_comparison.png) · [8000-pixel PNG](combined/realworld_six_case_comparison_large.png) · [PDF](combined/realworld_six_case_comparison.pdf). Rows pair each earlier side view with the new view: HONA, pickup, USPS. Columns are original photograph, input partial, KDE, CVAE, FM + RFNet.','',
      '**Inputs, preprocessing and GPU assignment.** Only the three listed new photographs were used. All use MoGe-2 Small at 512×384 / 1200 tokens, manual vehicle-only masks with two-pixel erosion, model-valid finite positive geometry, the unchanged robust 8-neighbor filter, and deterministic lexicographic FPS.','',
      '| New case | Exact source filename | GPU | Raw valid foreground | Clean before FPS | Unique FPS | Uniform scale |',
      '|---|---|---:|---:|---:|---:|---:|']
    for key,folder,label in cases:
        s=results[key];f=s['foreground'];b=s['preprocessing'];index=assignments['assignments'][key]['gpu_index']
        lines.append(f"| {label} | `{Path(s['source_image']).relative_to(ROOT)}` | {index} | {f['raw_foreground_points']:,} | {f['clean_foreground_points']:,} | 2,048 | {b['scale']:.6f} |")
    lines += ['','Each image has independent silhouettes and landmarks. Proper rotation, translation and **one uniform scale** preserve native **+X forward, +Y up** and aspect ratios. No axis stretching, reused landmark coordinates, model-output-driven normalization or alignment was used. Full-length/width priors remain those of the matching earlier vehicle: HONA **0.8800203 / 0.3781034**, pickup **0.8800203 / 0.3057698** (2.05/5.9 width/length), USPS **0.8800203 / 0.2588295** (2.5/8.5). These are declared centering/scale assumptions, not measured dimensions.','']
    for key,folder,label in cases:
        text=assessments[key].get('report_summary',json.dumps(assessments[key],ensure_ascii=False))
        lines += [f'**{label} preprocessing.** '+text,'']
    lines += ['**Models and fixed protocol.** The existing entrypoints/checkpoints/hyperparameters are unchanged:','',
      '- MoGe-2: `phase2/tools/moge_pilot.py`, local `phase2/checkpoints/moge2_vits/model.pt`, SHA-256 `79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc`; pinned code `925b8ed835a7a9cdb7578ba15c658a0afc969030`, weights revision `26b477f41595707c5db6770294c0d1721e8ed4ed`. Same PyTorch inference mode, official FP16 autocast, native SDPA and 3 GiB allocator cap.',
      '- KDE: `baselines.kde.ObservationGaussianKDE` (`scott_observation_v1`) through the existing `ObservationCompletionAdapter`; Scott bandwidth on mask-True observations, CPU.',
      f"- CVAE: `team_completion.load_cvae_predictor`, `{cvae['checkpoint']}` (seed-0 selected 50K), weights SHA-256 `{cvae['weights_sha256']}`.",
      f"- FM + RFNet: `experiments.cis5180_16k.api.load_completion`; selected FM 50K `{fm['Stage1']['path']}` → Euler50 → RFNet 120K `{fm['Stage2']['path']}` ×8. Model-state hashes: FM `{fm['Stage1']['model_sha256']}`, RFNet `{fm['Stage2']['model_sha256']}`.",'',
      'Seed **2026**, direct per-object key protocol, B1, unchanged mask handling and float32 completion outputs. No warm-ups, replay, favorable-sample selection, extra FM-only inference or hyperparameter tuning. All three methods within a case load the same saved NPZ. Each learned model’s state is unchanged after inference.','',
      '**Measured runtime and resources.** Call times include cold compilation/transfer where applicable. Concurrent workers share the existing two-core affinity, so these are not steady-state or cross-run speed benchmarks.','',
      '| Case | Stage | Call seconds | Worker wall seconds | Peak GPU MiB | Peak host GiB |',
      '|---|---|---:|---:|---:|---:|']
    for key,folder,label in cases:
        s=results[key];v=out/folder;jobs=resources[key]['jobs'];moge_time=json.loads((v/'moge/inference_receipt.json').read_text())['inference_seconds']
        for name,display in [('moge','MoGe-2 Small'),('kde','KDE'),('cvae','CVAE'),('fm_rfnet','FM + RFNet')]:
            u=jobs[name];call=moge_time if name=='moge' else s['models'][name]['inference_seconds'];g='— (CPU)' if u['peak_gpu_mib'] is None else str(round(u['peak_gpu_mib']))
            host=max(u['peak_tree_rss_bytes'],u.get('child_max_rss_bytes',0))/1024**3
            lines.append(f"| {label} | {display} | {call:.4f} | {u['runtime_seconds']:.3f} | {g} | {host:.2f} |")
    lines += ['','GPUs 1/2/3 were freshly checked idle before assignment; each GPU stage repeats occupancy checks. Per-image stages are sequential, with one visible assigned UUID. Numerical libraries retain two threads; JAX preallocation is disabled and memory fraction remains **0.06**. The unchanged watchdog retains 900-second maximum stages (300 for MoGe, 120 for CPU analysis), owned-process-group cleanup and sampled **8 GiB RSS / 4096 MiB VRAM targets per worker**, not hard memory ceilings. CPU analysis uses an 8 GiB address-space limit. Commands, preflights and 50 ms resource traces are under each case’s `commands/`.','',
      '**Viewpoint effects compared with the saved side views.**','']
    for key,folder,label in cases:lines += [f"- **{label}:** "+assessments[key].get('viewpoint_comparison','See the case assessment JSON.'),'']
    lines += ['These are qualitative observations from one fixed-seed result per viewpoint. Different MoGe errors, visible coverage and manual pose/center uncertainty accompany the viewpoint change. This does not measure statistical stability, establish causal improvement or support a general FM + RFNet superiority claim. USPS remains an intentionally out-of-distribution stress test. No ground truth or accuracy metrics are used.','',
      '**Artifacts and verification.**','']
    for key,folder,label in cases:
        lines.append(f"- **{label}:** [{folder}/]({folder}/); [row PNG]({folder}/completion/figures/comparison_row_large.png), [row PDF]({folder}/completion/figures/comparison_row.pdf), [three-view PNG]({folder}/completion/figures/comparison_three_views_large.png), [three-view PDF]({folder}/completion/figures/comparison_three_views.pdf).")
    lines += ['','Each case preserves original image/mask, raw MoGe maps and intrinsics, raw/clean foreground PLY, native processed points, landmark coordinates/overlay, source indices/UV/flat pixels, transform/inverse, model NPZ, exact XYZ PLY/NPY predictions, model receipts, summaries and resource log. `preprocessing_review.json` records the pre-inference visual gate; `viewpoint_assessment.json` records the comparison. All nine predictions are finite float32 `(16384,3)`; source-pixel membership, unique FPS, uniform singular values, inverse round-trips, checkpoint/input hashes and exact four-cloud PLY/array round-trips passed.','',
      'Figures use the inherited camera `(elevation=20°, azimuth=−55°)`, side `(0°,−90°)`, top `(90°,−90°)`, orthographic projection, `(X,Z,Y)` display, Y up, height viridis colors and point/typography style. Limits and zoom are common across methods within each case; every projected point fits. The six-case figure uses identical crop/resize for the four method tiles within a row, with photograph crops retaining aspect ratio. Between-case framing may differ; no model is independently scaled.','',
      '**Implementation:** small extensions to existing tools allow HONA/spec width priors, explicitly assigned GPU UUIDs, per-image stage locks and a six-row manifest for the existing combined renderer. Neural inference math, checkpoints and hyperparameters are unchanged. This report generator is the only new execution utility; image-specific JSON carries the preprocessing choices. Source snapshots and before/after preservation hashes are retained. Earlier artifacts/reports pass all preservation checks. No COLMAP, DA3, downloads, environment changes, retraining, commit or push.','']
    report=out/'REPORT.md';report.write_text('\n'.join(lines))
    for src in [*Path(__file__).parent.glob('*.py'),ROOT/'colmap/phase3_tools/infer_one.py',ROOT/'colmap/phase3_tools/render_compare.py',ROOT/'colmap/phase2/tools/prepare_partial.py',ROOT/'colmap/phase2/tools/moge_pilot.py',ROOT/'colmap/phase2/tools/safety.py']:
        dest=out/'code_snapshot'/src.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    summary=dict(status='completed',new_cases={key:str(out/folder/'completion/summary.json') for key,folder,label in cases},gpu_assignments=assignments,
        new_completion_calls=9,calls_per_model_per_case=1,earlier_cases_rerun=False,all_earlier_artifacts_preserved=True,preservation_count=len(checks),
        combined_rows=visual['row_order'],figure_sizes=figure_sizes,report=str(report),qualitative_only=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'final_artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):digest(p) for p in [report,*figures.glob('*')] if p.is_file()},indent=2)+'\n')
    print(json.dumps(summary,indent=2))
