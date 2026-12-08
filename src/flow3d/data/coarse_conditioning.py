"""E4 deterministic, padding-aware observation memory and common coarse references."""
from pathlib import Path
import hashlib
import json
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

ROOT=Path(__file__).resolve().parents[3]


def write(path,value):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,default=convert,indent=2,allow_nan=False)+'\n');temp.replace(path)


def read(path):return json.loads(Path(path).read_text())


def module_hash(module):
    digest=hashlib.sha256()
    for path,x in jax.tree_util.tree_flatten_with_path(nnx.state(module))[0]:
        if jax.dtypes.issubdtype(x.dtype,jax.dtypes.prng_key):x=jax.random.key_data(x)
        x=np.asarray(x);digest.update(str(path).encode());digest.update(str(x.shape).encode());digest.update(x.tobytes())
    return digest.hexdigest()


def dataset():
    from configs.car_fm_e4_base import get_arm
    from data_processing.dataset import PointCloudDataset,protect_official_test_split
    c=get_arm('C0');protect_official_test_split(c.data_root)
    return PointCloudDataset.build(c)


def load_encoder():
    """Restore only model.encoder from the actual selected checkpoint, never its decoder."""
    import orbax.checkpoint as ocp
    from models.ca_enc_fm import Encoder
    from models.coarse_conditioning_fm import freeze
    base=ROOT/'runs/car_fm_capacity_baseline_20261011_174741_628752'
    c=read(base/'config.json');from ml_collections import ConfigDict
    enc=Encoder(3,128,ConfigDict(c['encoder']),nnx.Rngs(0))
    target={'model':{'encoder':nnx.state(enc,nnx.Param)}};cp=ocp.PyTreeCheckpointer()
    try:
        state=cp.restore(base/'checkpoints/best/60000/default',args=ocp.args.PyTreeRestore(item=target,partial_restore=True,restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
        nnx.update(enc,state['model']['encoder'])
    finally:cp.close()
    return freeze(enc)


@nnx.jit
def frozen_features(encoder,points,mask):
    h=encoder.input_proj(points)
    for block in encoder.blocks:h=block(h,mask=mask)
    h=encoder.norm(h)
    weights=jax.nn.softmax(encoder.token_proj(h),axis=-1)*mask[...,None]
    pooled=jnp.einsum('bnt,bnd->btd',weights,h)/(weights.sum(1)[...,None]+1e-6)
    tokens=encoder.out2(nnx.silu(encoder.out1(pooled)))
    return jax.lax.stop_gradient(tokens.mean(1)),jax.lax.stop_gradient(h)


def fps_numpy(points,count):
    """Canonical XYZ start/tie order, float32 distances, no repeated row indices."""
    points=np.asarray(points,dtype=np.float32)
    order=np.lexsort((points[:,2],points[:,1],points[:,0]));p=points[order]
    minimum=np.full(len(p),np.inf,dtype=np.float32);used=np.zeros(len(p),bool);chosen=[];current=0
    for _ in range(min(count,len(p))):
        chosen.append(current);used[current]=True
        minimum=np.minimum(minimum,np.square(p-p[current]).sum(-1));current=int(np.argmax(np.where(used,-1.,minimum)))
    return order[np.array(chosen,dtype=int)]


@jax.jit
def fps512_sorted(points):
    """Batched GPU FPS on canonically sorted [B,16384,3] points."""
    b,n,_=points.shape;rows=jnp.arange(b)
    def advance(i,state):
        minimum,used,current,indices=state
        indices=indices.at[:,i].set(current);used=used.at[rows,current].set(True)
        distance=jnp.square(points-points[rows,current][:,None]).sum(-1)
        minimum=jnp.minimum(minimum,distance)
        current=jnp.argmax(jnp.where(used,-1.,minimum),axis=1)
        return minimum,used,current,indices
    state=(jnp.full((b,n),jnp.inf),jnp.zeros((b,n),bool),jnp.zeros((b,),jnp.int32),jnp.zeros((b,512),jnp.int32))
    return jax.lax.fori_loop(0,512,advance,state)[-1]


LOCAL_MAP=(np.random.default_rng(5501).normal(size=(12,128))/np.sqrt(12)).astype(np.float32)


def observed_memory(points,features,mask):
    """Actual FPS64 center XYZ; mean frozen H + fixed relative-geometry encoding."""
    xyz=np.asarray(points)[np.asarray(mask)];h=np.asarray(features)[np.asarray(mask)]
    memory=np.zeros((64,131),np.float32);valid=np.zeros(64,bool);radii=np.zeros(64,np.float32)
    if not len(xyz):return memory,valid,radii
    order=np.lexsort((xyz[:,2],xyz[:,1],xyz[:,0]));xyz,h=xyz[order],h[order]
    centers=fps_numpy(xyz,64)
    from scipy.spatial import cKDTree
    distance,neighbors=cKDTree(xyz).query(xyz[centers],k=min(32,len(xyz)),workers=1)
    if neighbors.ndim==1:neighbors=neighbors[:,None];distance=distance[:,None]
    relative=xyz[neighbors]-xyz[centers,None]
    geometry=np.concatenate((relative.mean(1),relative.std(1),relative.min(1),relative.max(1)),axis=-1)
    memory[:len(centers),:3]=xyz[centers];memory[:len(centers),3:]=h[neighbors].mean(1)+geometry@LOCAL_MAP
    valid[:len(centers)]=True;radii[:len(centers)]=distance[:,-1]
    return memory,valid,radii


def context(encoder,points,mask):
    """Inference API: observation arrays only. No GT, split, object ID or reference IDs."""
    g,h=jax.device_get(frozen_features(encoder,jax.device_put(points),jax.device_put(mask)))
    output=[observed_memory(x,f,m) for x,f,m in zip(points,h,mask)]
    return np.asarray(g),np.stack([x[0] for x in output]),np.stack([x[1] for x in output]),np.stack([x[2] for x in output])


def open_cache(out,split):
    root=Path(out)/'cache'
    return {k:np.load(root/f'{split}_{k}.npy',mmap_mode='r') for k in ['g','observed','mask','radii','target_rows']}


def common_cohorts(data):
    ids=list(data.val_ids);ratios=[]
    for obj in ids:
        box=np.quantile(data.ground_truth('val',obj),.99,axis=0)-np.quantile(data.ground_truth('val',obj),.01,axis=0)
        l,w=max(box[0],box[2]),min(box[0],box[2]);ratios.append([l/w,box[1]/l])
    ratios=np.array(ratios);z=np.log(ratios);z=(z-np.median(z,axis=0))/z.std(0)
    requested=['02958343/'+x for x in ['f8396813f9b4a1db40171a0815622f3f','bc1f5cf1f280065ce071bb57038d698c','1166b049a7230db9f50f5d46dfed0533']]
    selected=list(dict.fromkeys([ids.index(x) for x in requested]+np.argsort(-ratios[:,0])[:3].tolist()+np.argsort(-ratios[:,1])[:3].tolist()+np.argsort(np.square(z).sum(1))[:3].tolist()+np.linspace(0,99,12,dtype=int).tolist()))[:16]
    return dict(validation_ids=ids,diagnostic_ids=[ids[i] for i in selected],fixed_noise_ids=[ids[i] for i in np.linspace(0,99,12,dtype=int)],requested_ids=requested,ratios=ratios,shape_selection='Requested + top3 L/W + top3 H/L + 3 median log-proportion + evenly spaced, deduplicated first16')
