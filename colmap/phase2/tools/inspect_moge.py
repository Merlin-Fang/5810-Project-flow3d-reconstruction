"""CPU-only MoGe foreground audit; retain raw maps and show cleaned visible surface."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt
from geometry import write_ply,visualize


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run
    out=run/'inspection';out.mkdir(exist_ok=False)
    raw=np.load(run/'foreground_raw.npz',allow_pickle=False);xyz=raw['xyz'];rgb=raw['rgb'];uv=raw['uv']
    distance,_=cKDTree(xyz).query(xyz,k=9,workers=2);score=distance[:,1:].mean(1)
    med=np.median(score);sigma=1.4826*np.median(np.abs(score-med));keep=score<=med+3*max(sigma,1e-7)
    write_ply(out/'vehicle_raw.ply',xyz,rgb);write_ply(out/'vehicle_clean.ply',xyz[keep],rgb[keep])
    np.savez_compressed(out/'vehicle_clean.npz',xyz=xyz[keep],rgb=rgb[keep],uv=uv[keep])
    visualize(out/'views_raw',xyz,rgb,'MoGe-2 Small · one photograph · raw visible vehicle geometry')
    visualize(out/'views_clean',xyz[keep],rgb[keep],'MoGe-2 Small · one photograph · cleaned visible vehicle geometry')
    image=np.array(Image.open(run/'input_rgb.png'));depth=np.load(run/'depth.npy',allow_pickle=False)
    vehicle=np.array(Image.open(run/'vehicle_mask.png'))>0;valid=np.load(run/'foreground_valid_mask.npy',allow_pickle=False)
    overlay=image.copy();boundary=vehicle&~binary_erosion(vehicle,iterations=1);overlay[boundary]=[255,255,0];Image.fromarray(overlay).save(out/'mask_overlay.png')
    fig,axes=plt.subplots(1,3,figsize=(15,5));axes[0].imshow(overlay);axes[0].set_title('Only input image + manual silhouette')
    for ax,sel,title in [(axes[1],np.isfinite(depth)&(depth>0),'Predicted scene depth'),(axes[2],valid,'Valid masked vehicle depth')]:
        lo,hi=np.quantile(depth[sel],[.02,.98]);im=ax.imshow(np.where(sel,depth,np.nan),vmin=lo,vmax=hi,cmap='turbo');ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.035)
    for ax in axes:ax.axis('off')
    fig.tight_layout();fig.savefig(out/'depth_overview.png',dpi=140);plt.close(fig)
    summary=dict(raw_foreground_points=len(xyz),clean_foreground_points=int(keep.sum()),
        removed_points=int((~keep).sum()),filter='8-neighbor mean distance <= median + 3 robust sigma; no synthesized/duplicated points',
        clean_min_xyz=xyz[keep].min(0).tolist(),clean_max_xyz=xyz[keep].max(0).tolist(),
        vehicle_depth_quantiles=np.quantile(depth[valid],[.01,.1,.5,.9,.99]).tolist(),
        evaluation_setting='genuine single-image observation; predicted camera-space surface, not measured ground truth',
        quality_gate='Manual multi-angle inspection required; point count is not sufficient')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
