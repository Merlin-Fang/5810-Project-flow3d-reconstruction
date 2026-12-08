"""Verify exact exports, observed-point provenance, and fixed inference protocol."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'colmap/phase3_tools'))
from finalize import read_xyz_ply


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--vehicle',type=Path,required=True);a=p.parse_args();v=a.vehicle.resolve();run=v/'completion'
    if (run/'summary.json').exists():raise FileExistsError(run/'summary.json')
    cfg=json.loads((run/'config.json').read_text());base=json.loads(Path(cfg['inherited_configuration']).read_text())
    assert cfg['models']==base['models'] and cfg['seed']==base['seed']==2026 and cfg['key_policy']==base['key_policy']
    for key,value in base['environment'].items():
        if key not in ['JAX_COMPILATION_CACHE_DIR','MPLCONFIGDIR']:assert cfg['environment'][key]==value
    assert digest(cfg['input'])==digest(run/'input_arrays.npz')==cfg['input_sha256']
    prepared=Path(cfg['input']).parent;audit=json.loads((prepared/'preprocessing_audit.json').read_text())
    source=np.load(run/'input_arrays.npz');partial=source['partial'];mask=source['mask'];chosen=np.load(prepared/'source_indices.npy')
    assert partial.shape==(1,2048,3) and mask.shape==(1,2048) and mask.all() and partial.dtype==np.float32 and mask.dtype==bool
    assert len(np.unique(chosen))==len(chosen)==2048 and np.isfinite(partial).all()
    raw=np.load(v/'moge/inspection/vehicle_clean.npz');transform=np.load(prepared/'transform.npy');inverse=np.load(prepared/'inverse_transform.npy')
    expected=raw['xyz'][chosen]@transform[:3,:3].T+transform[:3,3]
    np.testing.assert_allclose(expected,partial[0],rtol=0,atol=4e-8)
    recovered=partial[0].astype('f8')@inverse[:3,:3].T+inverse[:3,3]
    assert np.max(np.abs(recovered-raw['xyz'][chosen]))<1e-5
    s=np.linalg.svd(transform[:3,:3])[1];assert s.max()/s.min()<1.000001 and np.linalg.det(transform[:3,:3])>0
    uv=np.load(prepared/'source_uv.npy');np.testing.assert_array_equal(raw['uv'][chosen],uv)
    np.testing.assert_array_equal(np.load(prepared/'source_flat_pixel_indices.npy'),uv[:,1]*512+uv[:,0])
    point_map=np.load(v/'moge/point_map.npy');np.testing.assert_array_equal(point_map[uv[:,1],uv[:,0]],raw['xyz'][chosen])
    np.testing.assert_array_equal(read_xyz_ply(run/'input_partial.ply'),partial[0])
    preservation={path:digest(path)==sha for path,sha in cfg['preservation'].items()};assert all(preservation.values())
    models={}
    for name in ['kde','cvae','fm_rfnet']:
        receipt=json.loads((run/(name+'_receipt.json')).read_text())
        assert receipt['status']=='completed' and receipt['forward_calls']==1 and receipt['forbidden_data_accesses']==[]
        assert receipt['input_sha256']==cfg['input_sha256'] and receipt['source_script_sha256']==digest(ROOT/'colmap/phase3_tools/infer_one.py')
        if name!='kde':assert receipt['model_states_unchanged']
        xyz=np.load(run/(name+'_output.npy'));assert xyz.shape==(16384,3) and xyz.dtype==np.float32 and np.isfinite(xyz).all()
        assert digest(run/(name+'_output.npy'))==receipt['output_sha256']
        np.testing.assert_array_equal(read_xyz_ply(run/(name+'_output.ply')),xyz)
        usage=json.loads((v/'commands'/name/'usage.json').read_text());assert usage['returncode']==0 and usage['stop_reason'] is None
        if name!='kde':
            assert usage['gpu_uuid']==cfg.get('gpu_uuid','GPU-629bacc6-5fca-fb0f-4ec0-dbfe023e7e33')
            assert receipt['jax_environment']['CUDA_VISIBLE_DEVICES']==usage['gpu_uuid']
        models[name]=dict(points=len(xyz),inference_seconds=receipt['inference_seconds'],load_seconds=receipt['model_load_seconds'],worker_seconds=usage['runtime_seconds'],
                         peak_gpu_mib=usage['peak_gpu_mib'],peak_host_bytes=max(usage['peak_tree_rss_bytes'],usage.get('child_max_rss_bytes',0)),forward_calls=1,output_sha256=receipt['output_sha256'])
    visual=json.loads((run/'figures/visualization.json').read_text());assert visual['main_figure_panels']==4 and visual['main_figure_rows']==1 and visual['all_projected_points_inside_panel']
    for lower,upper in visual['projected_panel_bounds_fraction']+visual['companion_projected_panel_bounds_fraction']:
        assert min(lower)>=.035 and max(upper)<=.965
    from PIL import Image
    assert Image.open(run/'figures/comparison_row.png').size==(3200,940)
    assert Image.open(run/'figures/comparison_row_large.png').size==(6400,1880)
    for name in ['comparison_row.pdf','comparison_three_views.png']:assert (run/'figures'/name).stat().st_size>0
    moge=json.loads((v/'moge/config.json').read_text());assert moge['checkpoint_sha256']==digest(moge['checkpoint'])=='79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'
    assert digest(moge['source'])==moge['source_sha256']==digest(v/'moge/original.jpeg')
    stages={p.parent.name:json.loads(p.read_text()) for p in (v/'commands').glob('*/usage.json')}
    assert all(u['returncode']==0 and u['stop_reason'] is None and u['cpu_affinity']==[0,1] for u in stages.values())
    foreground=json.loads((v/'moge/inspection/summary.json').read_text())
    assert stages['moge']['gpu_uuid']==cfg.get('gpu_uuid','GPU-629bacc6-5fca-fb0f-4ec0-dbfe023e7e33')
    summary=dict(status='completed',vehicle=v.name,pipeline_gpu_uuid=stages['moge']['gpu_uuid'],source_image=moge['source'],source_sha256=moge['source_sha256'],moge=moge,
                 foreground=foreground,prepared_input=str(prepared),preprocessing=audit,preprocessing_review=cfg['preprocessing_review'],
                 models=models,model_config=cfg['models'],seed=2026,input_sha256=cfg['input_sha256'],
                 input_points=2048,input_unique_observations=True,uniform_similarity_verified=True,exact_source_pixel_correspondence_verified=True,
                 ply_array_roundtrips='exact for all four clouds',checkpoints_and_inputs_unchanged=all(preservation.values()),preservation_checks=preservation,
                 inference_calls_per_model=1,visualization=visual,evaluation='Qualitative single-image generalization; no ground truth or quantitative accuracy claim')
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (run/'resource_log.json').write_text(json.dumps(dict(jobs=stages,monitored_targets=dict(host_rss_gib=8,gpu_vram_mib=4096),sample_interval_seconds=.05),indent=2)+'\n')
    paths=[*run.glob('*.ply'),*run.glob('*.npy'),*run.glob('*.npz'),*run.glob('*receipt.json'),*(run/'figures').glob('*')]
    (run/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(run)):digest(p) for p in paths if p.is_file()},indent=2)+'\n')
    print(json.dumps(dict(status='completed',vehicle=v.name,models=models),indent=2))
