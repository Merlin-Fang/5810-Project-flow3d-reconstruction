"""Undistortion-aware foreground extraction and per-view MVS quality inspection."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib.path import Path as Polygon
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from geometry import read_array,cameras,camera_matrix,poses,write_ply,read_ply,visualize
from safety import COLMAP_ROOT


def mask_for(camera,original,polygon):
    yy,xx=np.mgrid[:camera['height'],:camera['width']]
    knew=camera_matrix(camera);kold=camera_matrix(original)
    x=(xx-knew[0,2])/knew[0,0];y=(yy-knew[1,2])/knew[1,1]
    if original['model']!='SIMPLE_RADIAL':raise ValueError('Expected original SIMPLE_RADIAL calibration')
    radial=1+original['params'][3]*(x*x+y*y)
    ox=(x*radial*kold[0,0]+kold[0,2])/original['width']
    oy=(y*radial*kold[1,1]+kold[1,2])/original['height']
    mask=Polygon(polygon).contains_points(np.stack([ox,oy],-1).reshape(-1,2)).reshape(xx.shape)
    return binary_erosion(mask,iterations=2)


def load(run):
    cfg=json.loads((run/'config.json').read_text());ws=run/'workspace'
    cams=cameras(ws/'sparse_txt/cameras.txt');pose=poses(ws/'sparse_txt/images.txt')
    source=Path(cfg['sparse_model']);old_text=source.parents[1]/'text'/source.name
    oldcams=cameras(old_text/'cameras.txt');oldposes=poses(old_text/'images.txt')
    rois=json.loads((COLMAP_ROOT/'setup/vehicle_rois.json').read_text())['polygons']
    kind='geometric' if cfg['geometric'] else 'photometric';views={}
    for name in cfg['names']:
        c=cams[pose[name]['camera_id']];original=oldcams[oldposes[name]['camera_id']]
        rgb=np.array(Image.open(ws/'images'/name).convert('RGB'))
        depth=read_array(ws/'stereo/depth_maps'/(name+'.'+kind+'.bin'))
        mask=mask_for(c,original,rois[name])
        if depth.shape!=mask.shape:raise ValueError('Depth/mask/camera resolution mismatch')
        views[name]=dict(camera=c,pose=pose[name],rgb=rgb,depth=depth,mask=mask)
    return cfg,views


def depth_inspect(run):
    cfg,views=load(run);out=run/'depth_inspection';out.mkdir(exist_ok=False);summaries=[]
    fig,axes=plt.subplots(len(views),3,figsize=(13,3.5*len(views)),squeeze=False)
    for i,(name,v) in enumerate(views.items()):
        d=v['depth'];mask=v['mask'];rgb=v['rgb'];valid=np.isfinite(d)&(d>0);fg=valid&mask
        c=v['camera'];k=camera_matrix(c);yy,xx=np.nonzero(fg);z=d[fg]
        pc=np.column_stack([(xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z])
        pose=v['pose'];world=(pc-pose['t'])@pose['R']
        write_ply(out/(name+'_vehicle.ply'),world,rgb[fg])
        np.savez_compressed(out/(name+'_foreground.npz'),xyz=world.astype('f4'),rgb=rgb[fg],uv=np.column_stack([xx,yy]).astype('i4'))
        Image.fromarray(mask.astype('u1')*255).save(out/(name+'_vehicle_mask.png'))
        pos=d[valid];limits=np.quantile(pos,[.02,.98]) if len(pos) else [0,1]
        axes[i,0].imshow(rgb);axes[i,0].contour(mask,levels=[.5],colors=['yellow'],linewidths=.7);axes[i,0].set_title(name+' · mapped vehicle mask')
        for ax,selection,title in [(axes[i,1],valid,'All valid MVS depth'),(axes[i,2],fg,'Foreground MVS depth')]:
            image=ax.imshow(np.where(selection,d,np.nan),vmin=limits[0],vmax=limits[1],cmap='turbo');ax.set_title(title);fig.colorbar(image,ax=ax,fraction=.035)
        for ax in axes[i]:ax.axis('off')
        occupied=np.unique(np.column_stack([xx//20,yy//20]),axis=0).shape[0] if len(xx) else 0
        summaries.append(dict(image=name,scene_valid_depth_pixels=int(valid.sum()),vehicle_mask_pixels=int(mask.sum()),
            vehicle_valid_depth_pixels=int(fg.sum()),vehicle_mask_depth_coverage=float(fg.sum()/max(mask.sum(),1)),
            vehicle_depth_quantiles=np.quantile(z,[.01,.1,.5,.9,.99]).tolist() if len(z) else [],
            foreground_occupied_20px_cells=occupied,evaluation_setting=cfg['evaluation_setting']))
        visualize(out/(name+'_views'),world,rgb[fg],name+' · per-view MVS foreground (all-view camera poses)')
    fig.tight_layout();fig.savefig(out/'depth_overview.png',dpi=130);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n');print(json.dumps(summaries,indent=2))


def fused_inspect(run):
    cfg,views=load(run);out=run/'foreground';out.mkdir(exist_ok=False)
    xyz,rgb=read_ply(run/'fused_scene.ply');inside=np.zeros(len(xyz),np.int16);support=np.zeros(len(xyz),np.int16)
    for name,v in views.items():
        p=xyz@v['pose']['R'].T+v['pose']['t'];k=camera_matrix(v['camera'])
        u=np.rint(p[:,0]/np.maximum(p[:,2],1e-6)*k[0,0]+k[0,2]).astype(int)
        y=np.rint(p[:,1]/np.maximum(p[:,2],1e-6)*k[1,1]+k[1,2]).astype(int)
        valid=(p[:,2]>0)&(u>=0)&(u<v['mask'].shape[1])&(y>=0)&(y<v['mask'].shape[0]);ids=np.flatnonzero(valid)
        mask=v['mask'][y[ids],u[ids]];depth=v['depth'][y[ids],u[ids]]
        inside[ids]+=mask.astype('i2');support[ids]+=(mask&(depth>0)&(np.abs(depth-p[ids,2])<.02*np.maximum(depth,1e-6))).astype('i2')
    chosen=(inside>=2)&(support>=2);vehicle=xyz[chosen];colors=rgb[chosen]
    write_ply(out/'vehicle_raw.ply',vehicle,colors)
    if len(vehicle)>10:
        dist,_=cKDTree(vehicle).query(vehicle,k=9,workers=2);score=dist[:,1:].mean(1)
        clean=score<np.median(score)+3*max(np.median(np.abs(score-np.median(score)))*1.4826,1e-6)
    else:clean=np.ones(len(vehicle),bool)
    write_ply(out/'vehicle_clean.ply',vehicle[clean],colors[clean])
    np.savez_compressed(out/'vehicle_clean.npz',xyz=vehicle[clean].astype('f4'),rgb=colors[clean])
    visualize(out/'views_raw',vehicle,colors,'MVS fused vehicle · raw multi-view mask/depth support')
    visualize(out/'views_clean',vehicle[clean],colors[clean],'MVS fused vehicle · conservative neighbor filter')
    result=dict(scene_points=len(xyz),vehicle_raw_points=len(vehicle),vehicle_clean_points=int(clean.sum()),
        criterion='inside >=2 mapped silhouettes and agree with >=2 MVS depth maps to 2%; then 8-neighbor mean-distance median+3 robust sigma',
        per_view_counts=json.loads((run/'depth_inspection/summary.json').read_text()),evaluation_setting=cfg['evaluation_setting'],
        quality_gate='Visual review required: count alone is insufficient')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--mode',choices=['depth','fused'],required=True);a=p.parse_args()
    (depth_inspect if a.mode=='depth' else fused_inspect)(a.run)
