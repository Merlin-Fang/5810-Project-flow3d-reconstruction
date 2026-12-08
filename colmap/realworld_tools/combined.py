"""Assemble 3 x 5 slide figure from saved, identical-camera model renders.

All four cloud tiles in a row receive exactly the same image-space crop.
No point clouds are transformed, rerun, filtered or individually fitted.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cloud_tiles(path):
    image=np.array(Image.open(path).convert('RGB'));h,w=image.shape[:2]
    # The inherited renderer uses equal-width columns within [0.01,0.99].
    step=.98*w/4;panels=[];bounds=[]
    for col in range(4):
        x0=round(.01*w+col*step);x1=round(.01*w+(col+1)*step)
        panel=image[:,x0:x1];panels.append(panel)
        color=panel.max(-1).astype('i2')-panel.min(-1).astype('i2')>25
        color[:round(.22*h)]=False;color[round(.90*h):]=False
        y,x=np.nonzero(color);assert len(x)>0
        bounds.append([x.min(),y.min(),x.max()+1,y.max()+1])
    xmin,ymin=np.min(bounds,axis=0)[:2];xmax,ymax=np.max(bounds,axis=0)[2:]
    margin=round(step*.025)
    crop=[max(0,int(xmin)-margin),max(0,int(ymin)-margin),min(panels[0].shape[1],int(xmax)+margin),min(h,int(ymax)+margin)]
    x0,y0,x1,y1=crop
    return [p[y0:y1,x0:x1] for p in panels],crop


def photo_tile(photo,mask):
    image=Image.open(photo).convert('RGB');m=Image.open(mask).convert('L')
    x0,y0,x1,y1=m.getbbox();pad=round((x1-x0)*.025)
    box=[max(0,x0-pad),max(0,y0-pad),min(image.width,x1+pad),min(image.height,y1+pad)]
    return np.array(image.crop(box)),box


def padded(tile):
    image=Image.fromarray(tile);factor=min(1600/image.width,1050/image.height)
    image=image.resize((round(image.width*factor),round(image.height*factor)),Image.Resampling.LANCZOS)
    canvas=Image.new('RGB',(1600,1050),'white')
    canvas.paste(image,((1600-image.width)//2,(1050-image.height)//2))
    return np.array(canvas)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--cases',type=Path,help='Optional ordered list of label/run/moge rows')
    p.add_argument('--basename',default='realworld_three_vehicle_comparison')
    a=p.parse_args();out=a.root.resolve();figures=a.output.resolve() if a.output else out/'combined'
    figures.mkdir(exist_ok=False)
    hona=ROOT/'colmap/phase3_model_compare_20261204_211335'
    rows=[('HONA SUV',hona,ROOT/'colmap/phase2/moge_single_7279_small'),
          ('Pickup truck',out/'pickup_IMG_7263/completion',out/'pickup_IMG_7263/moge'),
          ('USPS truck · OOD stress test',out/'usps_IMG_7247/completion',out/'usps_IMG_7247/moge')]
    if a.cases:rows=[(r['label'],Path(r['run']),Path(r['moge'])) for r in json.loads(a.cases.read_text())]
    height=3.15*len(rows)+1.05
    fig,axes=plt.subplots(len(rows),5,figsize=(20,height),facecolor='white',squeeze=False)
    metadata=[];headers=['Original photograph','Input partial','KDE','CVAE','FM + RFNet']
    for row,(label,run,moge) in enumerate(rows):
        source=run/'figures/comparison_row_large.png';tiles,crop=cloud_tiles(source)
        photo,box=photo_tile(moge/'original.jpeg',moge/'vehicle_mask_original.png')
        for col,tile in enumerate([photo,*tiles]):
            ax=axes[row,col];ax.imshow(padded(tile),interpolation='none');ax.set_axis_off()
            if row==0:ax.set_title(headers[col],fontsize=17,fontweight='semibold',pad=22)
            if col>0:ax.text(.5,-.045,'2,048 observed points' if col==1 else '16,384 points',ha='center',va='top',transform=ax.transAxes,fontsize=11,color='#58616b')
        axes[row,0].text(0,1.015,label,transform=axes[row,0].transAxes,ha='left',va='bottom',fontsize=14,fontweight='semibold')
        visual=json.loads((run/'figures/visualization.json').read_text())
        metadata.append(dict(vehicle=label,source_row=str(source),source_row_sha256=digest(source),
            source_photo=str(moge/'original.jpeg'),photo_crop=box,shared_cloud_crop=crop,
            crop_applied_identically_to_all_four_methods=True,original_visualization=visual))
    fig.subplots_adjust(left=.015,right=.99,bottom=.735/height,top=1-.84/height,wspace=.035,hspace=.34)
    fig.text(.5,.2625/height,'Single-image MoGe-2 observations · native coordinates and common scale/view within each row · qualitative only; no ground truth',ha='center',fontsize=12,color='#58616b')
    fig.text(.5,.0525/height,'Photographs cropped to the vehicle. Predictions shown without point filtering or model-specific alignment; earlier results reused.',ha='center',fontsize=10,color='#58616b')
    fig.savefig(figures/(a.basename+'.png'),dpi=300,facecolor='white')
    fig.savefig(figures/(a.basename+'_large.png'),dpi=400,facecolor='white')
    fig.savefig(figures/(a.basename+'.pdf'),dpi=300,facecolor='white');plt.close(fig)
    with Image.open(figures/(a.basename+'.png')) as image:
        image.thumbnail((2000,round(100*height)),Image.Resampling.LANCZOS)
        image.save(figures/'preview.png')
    (figures/'visualization.json').write_text(json.dumps(dict(rows=len(rows),columns=5,row_order=[r[0] for r in rows],columns_order=headers,rows_metadata=metadata,
        assembly='Common crop of previously exported high-resolution orthographic point renders; no model reruns or geometry edits',
        same_scale_and_camera_within_each_row=True,independent_model_scaling=False,photo_aspect_ratio_preserved=True),indent=2)+'\n')
    print(f'Saved {len(rows)} x 5 combined high-resolution PNGs, PDF and visualization provenance.')
