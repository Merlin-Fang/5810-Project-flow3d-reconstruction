"""Dependency-light point/depth I/O and honest, isotropic inspection plots."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from inspect_model import html_view,read_model


def read_array(path):
    with Path(path).open('rb') as f:
        header=b''
        while header.count(b'&')<3:header+=f.read(1)
        w,h,c=map(int,header[:-1].split(b'&'))
        arr=np.fromfile(f,np.float32).reshape((w,h,c),order='F').transpose(1,0,2)
    return arr.squeeze(-1) if c==1 else arr


def cameras(path):
    result={}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith('#'):continue
        f=line.split();result[int(f[0])]=dict(model=f[1],width=int(f[2]),height=int(f[3]),params=np.array(list(map(float,f[4:]))))
    return result


def camera_matrix(camera):
    p=camera['params']
    if camera['model']=='PINHOLE':fx,fy,cx,cy=p
    elif camera['model'] in ('SIMPLE_PINHOLE','SIMPLE_RADIAL'):fx,cx,cy=p[:3];fy=fx
    else:raise ValueError(camera['model'])
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])


def poses(path):
    result={}
    for line in Path(path).read_text().splitlines():
        f=line.split()
        if not f or line.startswith('#') or len(f)<10 or not f[9].lower().endswith(('.jpeg','.jpg','.png')):continue
        w,x,y,z=map(float,f[1:5])
        r=np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],
                    [2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],
                    [2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]])
        result[f[9]]=dict(R=r,t=np.array(list(map(float,f[5:8]))),camera_id=int(f[8]))
    return result


def write_ply(path,xyz,rgb):
    xyz=np.asarray(xyz,np.float32);rgb=np.asarray(rgb,np.uint8)
    if xyz.shape!=rgb.shape or xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError('Invalid PLY points')
    dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    rows=np.empty(len(xyz),dtype=dtype)
    for i,n in enumerate(['x','y','z']):rows[n]=xyz[:,i]
    for i,n in enumerate(['red','green','blue']):rows[n]=rgb[:,i]
    with Path(path).open('xb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'%len(xyz)).encode());rows.tofile(f)


def read_ply(path):
    with Path(path).open('rb') as f:
        properties=[];count=0;fmt=None
        while True:
            line=f.readline().decode().strip();v=line.split()
            if v[:1]==['format']:fmt=v[1]
            if v[:2]==['element','vertex']:count=int(v[2])
            if v[:1]==['property'] and len(v)==3:properties.append((v[2],{'float':'<f4','double':'<f8','uchar':'u1','uint8':'u1','int':'<i4'}[v[1]]))
            if line=='end_header':break
        if fmt=='binary_little_endian':a=np.fromfile(f,dtype=properties,count=count)
        elif fmt=='ascii':
            values=np.loadtxt(f,max_rows=count,ndmin=2);a=np.empty(count,dtype=properties)
            for i,(n,_) in enumerate(properties):a[n]=values[:,i]
        else:raise ValueError(fmt)
    return np.column_stack([a[n] for n in ['x','y','z']]),np.column_stack([a[n] for n in ['red','green','blue']])


def visualize(out,xyz,rgb,title,centers=None,names=None,vertical_axis='z'):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    xyz=np.asarray(xyz);rgb=np.asarray(rgb)
    if not len(xyz):return
    ids=np.random.default_rng(5810).choice(len(xyz),min(30000,len(xyz)),replace=False)
    center=np.median(xyz,axis=0);lo,hi=np.quantile(xyz,[.01,.99],axis=0)
    radius=max(float(np.max(hi-lo))/2,1e-6)*1.08
    display=(xyz-center)/radius
    fig=plt.figure(figsize=(15,4.8))
    for i,(elev,azim) in enumerate([(15,25),(15,115),(85,25)]):
        ax=fig.add_subplot(1,3,i+1,projection='3d');ax.scatter(*display[ids].T,c=rgb[ids]/255.,s=.4,depthshade=False)
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xlabel='X / display radius',ylabel='Y / display radius',zlabel='Z / display radius')
        ax.set_box_aspect((1,1,1));ax.view_init(elev,azim,vertical_axis=vertical_axis)
    fig.suptitle(title+f' · {len(xyz):,} distinct points · one isotropic display scale');fig.tight_layout();fig.savefig(out/'multiview.png',dpi=150);plt.close(fig)
    c=np.empty((0,3)) if centers is None else np.asarray(centers)
    html_view(out/'viewer.html',xyz[ids],rgb[ids],np.ones(len(ids),bool),c,names or [])
    if vertical_axis=='y':
        page=(out/'viewer.html').read_text().replace('c.height/2+p[1]*s','c.height/2-p[1]*s').replace('y=c.height/2+q[1]*s','y=c.height/2-q[1]*s')
        (out/'viewer.html').write_text(page)
    (out/'display_transform.json').write_text(json.dumps(dict(center=center.tolist(),uniform_radius=radius,display_only=True,axes_scaled_identically=True),indent=2)+'\n')
