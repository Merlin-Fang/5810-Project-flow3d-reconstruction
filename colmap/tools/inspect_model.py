"""Inspect COLMAP TXT exports, vehicle silhouette support, and camera poses.

Manual polygons are an inspection proxy, not a learned segmentation or final crop.
No neural packages, remote JavaScript, or graphical desktop are required.
"""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as Polygon
from PIL import Image, ImageDraw, ImageOps


def read_model(folder):
    images = {}
    lines = (folder/'images.txt').read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip(); i += 1
        if not line or line.startswith('#'):
            continue
        fields = line.split()
        xy = lines[i].split(); i += 1
        q = np.array(list(map(float,fields[1:5])))
        w,x,y,z = q / np.linalg.norm(q)
        r = np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],
                      [2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],
                      [2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]])
        t = np.array(list(map(float,fields[5:8])))
        images[int(fields[0])] = dict(name=fields[9], center=-r.T@t,
                                      forward=r.T@np.array([0.,0.,1.]),
                                      xy=np.array(list(map(float,xy))).reshape(-1,3))
    points = []
    for line in (folder/'points3D.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        f = line.split()
        points.append(dict(id=int(f[0]),xyz=list(map(float,f[1:4])),
                           rgb=list(map(int,f[4:7])),error=float(f[7]),
                           track=list(zip(map(int,f[8::2]),map(int,f[9::2])))))
    return images,points


def write_ply(path, points):
    with path.open('x') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(points))
        f.write('property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p in points:
            f.write(' '.join(map(str,p['xyz']+p['rgb']))+'\n')


def html_view(path, xyz, rgb, candidate, centers, names):
    center = np.median(xyz,axis=0)
    scale = max(float(np.percentile(np.linalg.norm(xyz-center,axis=1),90)),1e-9)
    payload = dict(points=np.round((xyz-center)/scale,5).tolist(),
                   colors=rgb.astype(int).tolist(),vehicle=candidate.tolist(),
                   cameras=np.round((centers-center)/scale,5).tolist(),names=names)
    template = '''<!doctype html><meta charset="utf-8"><title>COLMAP sparse inspection</title>
<style>body{margin:0;background:#10131b;color:#eee;font:15px system-ui}header{position:absolute;padding:15px;z-index:1;background:#10131bdd}label{margin-right:15px}canvas{display:block;width:100vw;height:100vh}small{display:block;margin-top:9px;max-width:850px}</style>
<header><b>Sparse cloud and camera poses</b><p><label><input id="car" type="checkbox">Vehicle candidates only</label><label><input id="highlight" type="checkbox" checked>Highlight candidates</label><label><input id="cams" type="checkbox" checked>Cameras</label><button id="reset">Reset</button></p>
<small>Drag to rotate · scroll to zoom · cyan: manual-silhouette-supported candidates · amber: cameras. Components have independent coordinate frames. Candidate selection is approximate; inspect the image overlays. Coordinates below are centered/scaled for display only.</small><small id="counts"></small></header><canvas id="view"></canvas><script>
const d=PAYLOAD,c=document.getElementById('view'),ctx=c.getContext('2d');let yaw=.3,pitch=.3,zoom=1,drag=false,last;
function project(p){const a=p[0]*Math.cos(yaw)-p[2]*Math.sin(yaw),b=p[0]*Math.sin(yaw)+p[2]*Math.cos(yaw);return [a,p[1]*Math.cos(pitch)-b*Math.sin(pitch),p[1]*Math.sin(pitch)+b*Math.cos(pitch)]}
function draw(){c.width=innerWidth*devicePixelRatio;c.height=innerHeight*devicePixelRatio;ctx.fillStyle='#10131b';ctx.fillRect(0,0,c.width,c.height);const s=Math.min(c.width,c.height)*.36*zoom,car=document.getElementById('car').checked,hi=document.getElementById('highlight').checked;
let pts=d.points.map((p,i)=>[...project(p),i]).filter(p=>!car||d.vehicle[p[3]]).sort((a,b)=>b[2]-a[2]);for(const p of pts){const i=p[3];ctx.fillStyle=hi&&d.vehicle[i]?'#38e8e0':`rgb(${d.colors[i].join(',')})`;ctx.fillRect(c.width/2+p[0]*s,c.height/2+p[1]*s,2*devicePixelRatio,2*devicePixelRatio)}
if(document.getElementById('cams').checked){ctx.fillStyle='#ffbc5a';ctx.font=`${11*devicePixelRatio}px system-ui`;d.cameras.forEach((p,i)=>{const q=project(p),x=c.width/2+q[0]*s,y=c.height/2+q[1]*s;ctx.fillRect(x-3,y-3,6,6);ctx.fillText(d.names[i],x+5,y)})}document.getElementById('counts').textContent=`${d.points.length} scene points; ${d.vehicle.filter(Boolean).length} vehicle candidates; ${d.cameras.length} cameras`;}
c.onpointerdown=e=>{drag=true;last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=()=>drag=false;c.onpointermove=e=>{if(drag){yaw+=(e.clientX-last[0])*.008;pitch+=(e.clientY-last[1])*.008;last=[e.clientX,e.clientY];draw()}};c.onwheel=e=>{e.preventDefault();zoom=Math.max(.05,Math.min(30,zoom*Math.exp(-e.deltaY*.001)));draw()};document.querySelectorAll('input').forEach(e=>e.onchange=draw);document.getElementById('reset').onclick=()=>{yaw=.3;pitch=.3;zoom=1;draw()};onresize=draw;draw();</script>'''
    path.write_text(template.replace('PAYLOAD',json.dumps(payload,separators=(',',':'))))


def inspect(args):
    out = args.run/'inspection'
    out.mkdir(exist_ok=False)
    roi_data = json.loads(args.rois.read_text()) if args.rois else {}
    polygons = roi_data.get('polygons',{})
    manifests = json.loads((args.run/'config.json').read_text())['image_manifest']
    dims = {r['name']:(r['width'],r['height']) for r in manifests}
    summaries = []
    for folder in sorted((args.run/'text').iterdir()):
        images, points = read_model(folder)
        xyz = np.array([p['xyz'] for p in points],float).reshape(-1,3)
        rgb = np.array([p['rgb'] for p in points],float).reshape(-1,3)
        candidate = []
        support = {}
        for p in points:
            inside = 0; observed = 0
            for image_id,idx in p['track']:
                image = images[image_id]
                if image['name'] in polygons:
                    width,height = dims[image['name']]
                    xy = image['xy'][idx,:2]/[width,height]
                    inside += int(Polygon(polygons[image['name']]).contains_point(xy))
                    observed += 1
            keep = inside >= 2 and observed > 0 and inside/observed >= .75
            candidate.append(keep)
            support[p['id']] = dict(inside=inside,observed=observed,candidate=keep)
        candidate = np.array(candidate,dtype=bool)
        component = out/f'component_{folder.name}'
        component.mkdir()
        (component/'vehicle_support.json').write_text(json.dumps(support,indent=2)+'\n')
        write_ply(component/'vehicle_candidates.ply',[p for p,k in zip(points,candidate) if k])
        centers = np.array([im['center'] for im in images.values()])
        names = [im['name'] for im in images.values()]
        summary = dict(component=folder.name,registered_images=len(images),registered_names=names,
                       input_images=len(manifests),registered_fraction=len(images)/len(manifests),
                       points3D=len(points),mean_track_length=float(np.mean([len(p['track']) for p in points])) if points else None,
                       mean_reprojection_error_pixels=float(np.mean([p['error'] for p in points])) if points else None,
                       vehicle_candidates=int(candidate.sum()),vehicle_fraction=float(candidate.mean()) if points else 0,
                       vehicle_mean_track_length=float(np.mean([len(p['track']) for p,k in zip(points,candidate) if k])) if candidate.any() else None,
                       vehicle_mean_reprojection_error_pixels=float(np.mean([p['error'] for p,k in zip(points,candidate) if k])) if candidate.any() else None,
                       vehicle_criterion='>=2 observations inside hand-marked silhouettes and >=75% of annotated track observations inside; approximate foreground proxy')
        summaries.append(summary)
        if not points:
            continue
        html_view(component/'viewer.html',xyz,rgb,candidate,centers,names)
        fig = plt.figure(figsize=(15,9))
        for row in range(2):
            cloud = xyz if row == 0 else xyz[candidate]
            colors = rgb/255 if row == 0 else rgb[candidate]/255
            bounds = cloud if len(cloud) else xyz
            mid = np.median(bounds,axis=0)
            span = max(float(np.max(np.percentile(bounds,98,axis=0)-np.percentile(bounds,2,axis=0))),1e-3)*.6
            for col,(elev,azim) in enumerate([(20,30),(20,120),(80,30)]):
                ax=fig.add_subplot(2,3,row*3+col+1,projection='3d')
                ax.scatter(*cloud.T,c=colors,s=2 if row==0 else 5,depthshade=False)
                if row == 0:
                    ax.scatter(*centers.T,c='darkorange',s=16,marker='^',label='cameras')
                    for im in images.values():
                        v=im['forward']*span*.12
                        ax.quiver(*im['center'],*v,color='darkorange',linewidth=.7)
                ax.set(xlim=(mid[0]-span,mid[0]+span),ylim=(mid[1]-span,mid[1]+span),zlim=(mid[2]-span,mid[2]+span),xlabel='COLMAP X',ylabel='Y',zlabel='Z')
                ax.set_box_aspect((1,1,1));ax.view_init(elev,azim)
                ax.set_title(('Scene' if row==0 else 'Vehicle silhouette candidates')+f' · {len(cloud):,} pts')
        fig.suptitle(f'Component {folder.name}: {len(images)}/{len(manifests)} cameras · arbitrary SfM coordinates')
        fig.tight_layout();fig.savefig(component/'multiview.png',dpi=140);plt.close(fig)
        # Projected observations distinguish scene registration from vehicle support.
        columns=4;w,h=480,385
        sheet=Image.new('RGB',(columns*w,((len(images)+columns-1)//columns)*h),'#eeeeee')
        for k,(image_id,im) in enumerate(images.items()):
            image=Image.open(args.images/im['name']).convert('RGB');image.thumbnail((w,350))
            draw=ImageDraw.Draw(image);sx=image.width/dims[im['name']][0];sy=image.height/dims[im['name']][1]
            if im['name'] in polygons:
                poly=[(x*image.width,y*image.height) for x,y in polygons[im['name']]]
                draw.line(poly+[poly[0]],fill='#ffff00',width=2)
            count=0
            for x,y,pid in im['xy']:
                if int(pid)<0 or int(pid) not in support:
                    continue
                keep=support[int(pid)]['candidate'];count+=int(keep)
                px,py=x*sx,y*sy;r=2
                draw.ellipse((px-r,py-r,px+r,py+r),fill='#00ffff' if keep else '#ff5555')
            x0=(k%columns)*w;y0=(k//columns)*h;sheet.paste(image,(x0,y0))
            ImageDraw.Draw(sheet).text((x0+5,y0+355),f"{im['name']} · {count} vehicle observations",fill='black')
        sheet.save(component/'reprojection_overlays.jpg',quality=92)
    registered=set(n for s in summaries for n in s['registered_names'])
    result=dict(input_images=len(manifests),registered_unique_images=len(registered),
                registered_unique_fraction=len(registered)/len(manifests),components=len(summaries),
                unregistered_images=sorted(set(dims)-registered),models=summaries,
                note='Separate components have unrelated coordinates and scales; never merge directly.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with sqlite3.connect(args.run/'database.db') as db:
        rows=db.execute('select image_id,name from images order by image_id').fetchall()
        matrix=np.zeros((len(rows),len(rows)),int);lookup={r[0]:i for i,r in enumerate(rows)}
        for pair_id,n in db.execute('select pair_id,rows from two_view_geometries'):
            a,b=divmod(pair_id,2147483647)
            if a in lookup and b in lookup: matrix[lookup[a],lookup[b]]=matrix[lookup[b],lookup[a]]=n
    fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(matrix,cmap='viridis');fig.colorbar(im,ax=ax,label='Verified matches')
    ax.set_xticks(range(len(rows)),[r[1] for r in rows],rotation=70);ax.set_yticks(range(len(rows)),[r[1] for r in rows])
    for i in range(len(rows)):
        for j in range(len(rows)):
            if i!=j: ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=7,color='white')
    ax.set_title('Exhaustive matching: geometric inliers per image pair');fig.tight_layout();fig.savefig(out/'matching_graph.png',dpi=130);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--images',type=Path,required=True);p.add_argument('--rois',type=Path)
    inspect(p.parse_args())
