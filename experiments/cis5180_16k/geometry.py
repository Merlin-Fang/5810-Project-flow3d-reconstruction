"""GPU-native PointNet++ geometry; discrete indices are outside autodiff.

Radius neighborhoods select nearest K in-radius points (rather than upstream
CUDA's first K). Missing entries are explicitly masked, including ragged FPS.
Only <=2048-point clouds enter these routines, never the dense16K outputs.
"""
import jax
import jax.numpy as jnp


def gather(x,index):return jax.vmap(lambda a,i:a[i])(x,index)


def fps(x,valid,count):
    source=jax.lax.stop_gradient(x);valid=jax.lax.stop_gradient(valid)
    b,n,_=source.shape
    if count>n:raise ValueError('FPS static output count exceeds padded input')
    first=jnp.argmax(valid,axis=1);min_distance=jnp.full((b,n),jnp.inf);indices=jnp.zeros((b,count),jnp.int32)
    def advance(i,state):
        distance,current,result=state
        result=jax.lax.dynamic_update_slice(result,current[:,None],(0,i))
        center=gather(source,current[:,None]);d=jnp.square(source-center).sum(-1)
        distance=jnp.minimum(distance,d)
        current=jnp.argmax(jnp.where(valid,distance,-jnp.inf),axis=1).astype(jnp.int32)
        return distance,current,result
    _,_,indices=jax.lax.fori_loop(0,count,advance,(min_distance,first,indices))
    selected_valid=jnp.arange(count)[None]<valid.sum(1,keepdims=True)
    return indices,selected_valid


def neighbors(query,reference,reference_mask,k=32,radius=None,query_mask=None):
    a,b=jax.lax.stop_gradient(query),jax.lax.stop_gradient(reference)
    d2=jnp.square(a[:,:,None]-b[:,None]).sum(-1)
    d2=jnp.where(reference_mask[:,None],d2,jnp.inf)
    negative,index=jax.lax.top_k(-d2,min(k,reference.shape[1]));distance=-negative
    exists=jnp.isfinite(distance)
    if radius is not None:exists=exists & (distance<=radius*radius)
    if query_mask is not None:exists=exists & query_mask[...,None]
    return index,exists,distance


def interpolate(query,reference,features,reference_mask,query_mask,k=8):
    ix,valid,d2=neighbors(query,reference,reference_mask,k,query_mask=query_mask)
    d=jnp.sqrt(jnp.maximum(d2,0.))
    weight=jnp.where(valid,1/jnp.maximum(d,1e-8),0.)
    weight=weight/jnp.maximum(weight.sum(-1,keepdims=True),1e-30)
    return (gather(features,ix)*weight[...,None]).sum(2)


def pyramid(x,valid,counts=(1024,256,64,16)):
    points=[x];masks=[valid];subsets=[]
    for count in counts:
        ix,mask=fps(points[-1],masks[-1],count);subsets.append(ix)
        points.append(gather(points[-1],ix));masks.append(mask)
    return points,masks,subsets
