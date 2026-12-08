"""Collect Phase 2 measurements and produce equal-scale qualitative figures."""
import argparse,csv,hashlib,json,shutil,sqlite3,subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from geometry import read_ply,poses
from safety import COLMAP_ROOT

ROOT=COLMAP_ROOT/'phase2'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'results');args=parser.parse_args()
    out=args.output;out.mkdir(exist_ok=False)
    sparse=ROOT/'sparse_2048_f8192_guided';models=json.loads((sparse/'inspection/summary.json').read_text())
    ims={}
    sys_source=COLMAP_ROOT/'tools'
    import sys
    sys.path.insert(0,str(sys_source));from inspect_model import read_model
    images,points=read_model(sparse/'text/0');support=json.loads((sparse/'inspection/component_0/vehicle_support.json').read_text())
    spanning=[p for p in points if any(images[i]['name']<'IMG_7288.jpeg' for i,_ in p['track']) and any(images[i]['name']>='IMG_7288.jpeg' for i,_ in p['track'])]
    connectivity={}
    for label,path in [('phase1',COLMAP_ROOT/'runs/all13_1600_f4096/database.db'),('phase2',sparse/'database.db')]:
        with sqlite3.connect(path) as db:
            names=dict(db.execute('select image_id,name from images'));cross=[];bridge=0
            for pair,n in db.execute('select pair_id,rows from two_view_geometries where rows>0'):
                a,b=divmod(pair,2147483647)
                if set([names[a],names[b]])=={'IMG_7287.jpeg','IMG_7288.jpeg'}:bridge=n
                if (names[a]<'IMG_7288.jpeg')!=(names[b]<'IMG_7288.jpeg'):cross.append(dict(a=names[a],b=names[b],inliers=n))
        connectivity[label]=dict(cross_sequence_pairs=len(cross),max_cross_sequence_inliers=max(x['inliers'] for x in cross),direct_7287_7288_inliers=bridge,pairs=cross)
    connectivity.update(cross_sequence_3d_tracks=len(spanning),vehicle_supported_cross_sequence_tracks=sum(support[str(p['id'])]['candidate'] for p in spanning))
    stages=[]
    for base in [sparse/'stages',ROOT/'mvs_pilot_800_4views/stages',ROOT/'mvs_refine_geom_800_4views/stages',ROOT/'setup']:
        for path in sorted(base.glob('*/usage.json')):
            u=json.loads(path.read_text());stages.append(dict(job=str(path.parent.relative_to(ROOT)),seconds=u['runtime_seconds'],returncode=u.get('returncode'),
                host_peak_bytes=max(u['peak_tree_rss_bytes'],u.get('child_max_rss_bytes',0)),gpu_peak_mib=u['peak_gpu_mib'],stop_reason=u['stop_reason']))
    with (out/'stage_resources.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(stages[0]));writer.writeheader();writer.writerows(stages)
    sizes={name:int(subprocess.check_output(['du','-s','-B1',str(ROOT/name)],text=True).split()[0]) for name in ['sparse_2048_f8192_guided','mvs_pilot_800_4views','mvs_refine_geom_800_4views','moge_single_7279_small','partial_moge_7279_review_v2','envs/moge2','checkpoints','vendor']}
    result=dict(sparse=models,connectivity=connectivity,
        dense_photometric=json.loads((ROOT/'mvs_pilot_800_4views/foreground/summary.json').read_text()),
        dense_geometric=json.loads((ROOT/'mvs_refine_geom_800_4views/foreground/summary.json').read_text()),
        moge=json.loads((ROOT/'moge_single_7279_small/inspection/summary.json').read_text()),
        moge_inference=json.loads((ROOT/'moge_single_7279_small/inference_receipt.json').read_text()),
        preprocessing=json.loads((ROOT/'partial_moge_7279_review_v2/preprocessing_audit.json').read_text()),stages=stages,disk_bytes=sizes,
        peak_host_bytes=max(x['host_peak_bytes'] for x in stages),peak_gpu_mib=max(x['gpu_peak_mib'] or 0 for x in stages))
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    # All classical outputs already share Experiment A's coordinate system.
    # One display-only rotation/scale is applied identically to these three rows.
    sparse_xyz,sparse_rgb=read_ply(sparse/'inspection/component_0/vehicle_candidates.ply')
    photo_xyz,photo_rgb=read_ply(ROOT/'mvs_pilot_800_4views/foreground/vehicle_clean.ply')
    geom_xyz,geom_rgb=read_ply(ROOT/'mvs_refine_geom_800_4views/foreground/vehicle_clean.ply')
    _,_,v=np.linalg.svd(geom_xyz-np.median(geom_xyz,0),full_matrices=False);forward=v[0]
    pose=poses(sparse/'text/0/images.txt')['IMG_7279.jpeg'];camera_right=pose['R'][0];camera_up=-pose['R'][1]
    if forward.dot(camera_right)<0:forward=-forward
    up=camera_up-forward*camera_up.dot(forward);up/=np.linalg.norm(up);side=np.cross(forward,up);r=np.stack([forward,up,side])
    bound=np.quantile(sparse_xyz@r.T,[.01,.99],axis=0);center=bound.mean(0);scale=.88/(bound[1,0]-bound[0,0])
    groups=[('COLMAP sparse · 13 images',sparse_xyz,sparse_rgb),('MVS photometric · 4 stereo images',photo_xyz,photo_rgb),('MVS geometric refinement · 4 stereo images',geom_xyz,geom_rgb)]
    groups=[(name,(x@r.T-center)*scale,c) for name,x,c in groups]
    x,c=read_ply(ROOT/'partial_moge_7279_review_v2/vehicle_native.ply');groups.append(('MoGe-2 Small · genuine single image',x,c))
    fig=plt.figure(figsize=(15,17));clipped={};display_scales={}
    for row,(label,x,c) in enumerate(groups):
        # Compare visible surface coverage at equal longitudinal display spans.
        # This display operation is NEVER used as a model-input transform.
        lo,hi=np.quantile(x[:,0],[.005,.995]);display_scale=.88/(hi-lo)
        x=(x-np.array([(lo+hi)/2,0.,0.]))*display_scale
        display_scales[label]=dict(uniform_scale=display_scale,longitudinal_center=float((lo+hi)/2),target_robust_longitudinal_span=.88)
        ids=np.random.default_rng(5810).choice(len(x),min(20000,len(x)),replace=False)
        clipped[label]=float(np.mean(np.any(np.abs(x)>.55,axis=1)))
        for col,(el,az) in enumerate([(15,25),(15,115),(85,25)]):
            ax=fig.add_subplot(4,3,row*3+col+1,projection='3d');ax.scatter(*x[ids].T,c=c[ids]/255,s=.5,depthshade=False)
            ax.set(xlim=(-.55,.55),ylim=(-.55,.55),zlim=(-.55,.55),xlabel='X',ylabel='Y up',zlabel='Z')
            ax.set_box_aspect((1,1,1));ax.view_init(el,az,vertical_axis='y');ax.set_title(label+f'\n{len(x):,} foreground points')
    fig.suptitle('Qualitative surface coverage · identical axis limits and object-relative scale\nIndependent monocular geometry is not registered ground truth; no cross-method metric is computed',fontsize=13)
    fig.tight_layout();fig.savefig(out/'equal_scale_comparison.png',dpi=135);plt.close(fig)
    (out/'comparison_display_audit.json').write_text(json.dumps(dict(classical_rotation=r.tolist(),classical_center_rotated=center.tolist(),classical_uniform_scale=scale,per_row_display_scales=display_scales,view_limits=[-.55,.55],clipped_fraction=clipped,display_only=True,cross_method_registration_claimed=False),indent=2)+'\n')
    print(json.dumps(dict(peak_host_gib=result['peak_host_bytes']/1024**3,peak_gpu_mib=result['peak_gpu_mib'],connectivity=connectivity),indent=2))


if __name__=='__main__':main()
