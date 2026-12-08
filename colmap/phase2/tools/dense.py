"""Explicit staged COLMAP MVS; depth inspection precedes fusion/expansion."""
import argparse,json,sys
from pathlib import Path
from safety import run,COLMAP,COLMAP_ROOT,GPU,PYTHON


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','stereo','inspect','fuse','extract'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,default=COLMAP_ROOT/'phase2/sparse_2048_f8192_guided/sparse/0')
    p.add_argument('--names',nargs='+',default=['IMG_7279.jpeg','IMG_7280.jpeg','IMG_7281.jpeg','IMG_7282.jpeg'])
    p.add_argument('--resolution',type=int,default=800);p.add_argument('--iterations',type=int,default=3)
    p.add_argument('--geometric',action='store_true');a=p.parse_args();out=a.output.resolve()
    if a.stage=='prepare':
        out.mkdir(parents=True,exist_ok=False)
        if not 3<=len(a.names)<=13 or a.resolution>1024:raise ValueError('Conservative 3..13 image, <=1024px workspace')
        config=dict(sparse_model=str(a.model.resolve()),names=a.names,resolution=a.resolution,
                    iterations=a.iterations,num_samples=5,cache_gib=.5,max_source_views=3,
                    geometric=a.geometric,evaluation_setting='controlled partial: selected stereo images, but camera poses estimated with all 13 photographs',
                    expected_storage_upper_gib=1,undistorted_mask_mapping='PINHOLE rays mapped through original SIMPLE_RADIAL calibration')
        (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        (out/'image_list.txt').write_text('\n'.join(a.names)+'\n')
        run([COLMAP,'image_undistorter','--image_path',COLMAP_ROOT/'HONA_2048','--input_path',a.model.resolve(),
             '--output_path',out/'workspace','--output_type','COLMAP','--image_list_path',out/'image_list.txt',
             '--max_image_size',str(a.resolution),'--num_patch_match_src_images','3'],out/'stages/undistort')
        (out/'workspace/sparse_txt').mkdir()
        run([COLMAP,'model_converter','--input_path',out/'workspace/sparse','--output_path',out/'workspace/sparse_txt',
             '--output_type','TXT'],out/'stages/export_cameras')
        # Every selected image is also a reference. Thus all named sources have
        # depth maps if geometric consistency is enabled in a later pilot.
        blocks=[]
        for i,name in enumerate(a.names):
            source_ids=sorted((j for j in range(len(a.names)) if j!=i),key=lambda j:abs(j-i))[:3]
            blocks += [name,', '.join(a.names[j] for j in source_ids)]
        (out/'patch-match.explicit.cfg').write_text('\n'.join(blocks)+'\n')
        # These are newly generated config files in a new Phase 2 workspace.
        (out/'workspace/stereo/patch-match.cfg').write_text('\n'.join(blocks)+'\n')
        (out/'workspace/stereo/fusion.cfg').write_text('\n'.join(a.names)+'\n')
    else:
        cfg=json.loads((out/'config.json').read_text());size=str(cfg['resolution']);ws=out/'workspace'
        if a.stage=='stereo':
            run([COLMAP,'patch_match_stereo','--workspace_path',ws,'--workspace_format','COLMAP',
                 '--PatchMatchStereo.gpu_index','0','--PatchMatchStereo.max_image_size',size,
                 '--PatchMatchStereo.cache_size','0.5','--PatchMatchStereo.num_iterations',str(cfg['iterations']),
                 '--PatchMatchStereo.num_samples','5','--PatchMatchStereo.window_radius','5',
                 '--PatchMatchStereo.window_step','2','--PatchMatchStereo.geom_consistency',str(int(cfg['geometric'])),
                 '--PatchMatchStereo.filter','1','--PatchMatchStereo.filter_min_ncc','0.3',
                 '--PatchMatchStereo.filter_min_num_consistent','2',
                 '--PatchMatchStereo.write_consistency_graph','0'],out/'stages/stereo',gpu=GPU)
        elif a.stage=='fuse':
            if not (out/'depth_inspection/summary.json').exists():raise RuntimeError('Inspect depth maps first')
            run([COLMAP,'stereo_fusion','--workspace_path',ws,'--workspace_format','COLMAP',
                 '--input_type','geometric' if cfg['geometric'] else 'photometric','--output_path',out/'fused_scene.ply',
                 '--StereoFusion.num_threads','2','--StereoFusion.cache_size','0.5','--StereoFusion.use_cache','1',
                 '--StereoFusion.max_image_size',size,'--StereoFusion.min_num_pixels','3',
                 '--StereoFusion.check_num_images','3','--StereoFusion.max_traversal_depth','10'],out/'stages/fusion')
        else:
            run([PYTHON,Path(__file__).with_name('inspect_dense.py'),'--run',out,
                 '--mode','depth' if a.stage=='inspect' else 'fused'],out/'stages'/('inspect_depth' if a.stage=='inspect' else 'extract_foreground'))


if __name__=='__main__':main()
