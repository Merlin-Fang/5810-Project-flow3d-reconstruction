"""Isolated deterministic completion/refinement diagnostics for the overnight run.

No model registry or existing FM implementation is modified. Chamfer training
uses exact squared distances; evaluation keeps the repository's Euclidean CD.
"""
import jax
import jax.numpy as jnp
from flax import nnx


def nearest_indices(p,q,query_chunk=128,reference_chunk=512):
    """Exact NN search with two bounded axes, lexicographic first-index ties.

    Search inputs are stop_gradient: the loss below differentiates the exact
    selected squared distances, which is the correct piecewise derivative.
    The reverse pass never retains a full N×M distance tensor.
    """
    p,q=jax.lax.stop_gradient(p),jax.lax.stop_gradient(q)
    b,n,_=p.shape;m=q.shape[1]
    if n==0 or m==0:raise ValueError('nonempty complete clouds required')
    nc=(n+query_chunk-1)//query_chunk;mc=(m+reference_chunk-1)//reference_chunk
    pp=jnp.pad(p,((0,0),(0,nc*query_chunk-n),(0,0)))
    qq=jnp.pad(q,((0,0),(0,mc*reference_chunk-m),(0,0)))
    def query_block(i,result):
        x=jax.lax.dynamic_slice(pp,(0,i*query_chunk,0),(b,query_chunk,3))
        def ref_block(j,state):
            best,where=state
            y=jax.lax.dynamic_slice(qq,(0,j*reference_chunk,0),(b,reference_chunk,3))
            d=jnp.square(x[:,:,None,:]-y[:,None,:,:]).sum(-1)
            valid=j*reference_chunk+jnp.arange(reference_chunk)<m
            d=jnp.where(valid[None,None],d,jnp.inf)
            wi=jnp.argmin(d,-1);di=jnp.take_along_axis(d,wi[...,None],axis=-1)[...,0]
            take=di<best
            return jnp.minimum(di,best),jnp.where(take,j*reference_chunk+wi,where)
        _,where=jax.lax.fori_loop(0,mc,ref_block,(jnp.full((b,query_chunk),jnp.inf),jnp.zeros((b,query_chunk),jnp.int32)))
        return jax.lax.dynamic_update_slice(result,where,(0,i*query_chunk))
    return jax.lax.fori_loop(0,nc,query_block,jnp.zeros((b,nc*query_chunk),jnp.int32))[:,:n]


def exact_squared_chamfer(p,q,query_chunk=128,reference_chunk=512):
    ip=nearest_indices(p,q,query_chunk,reference_chunk);iq=nearest_indices(q,p,query_chunk,reference_chunk)
    nearest_q=jnp.take_along_axis(q,ip[...,None],axis=1)
    nearest_p=jnp.take_along_axis(p,iq[...,None],axis=1)
    return .5*(jnp.square(p-nearest_q).sum(-1).mean()+jnp.square(q-nearest_p).sum(-1).mean())


class ConditionalPointBlock(nnx.Module):
    def __init__(self,rngs):
        self.norm=nnx.LayerNorm(128,rngs=rngs)
        self.film=nnx.Linear(128,256,rngs=rngs)
        self.ffn1=nnx.Linear(128,256,rngs=rngs);self.ffn2=nnx.Linear(256,128,rngs=rngs)
    def __call__(self,h,g):
        gamma,beta=jnp.split(self.film(g),2,-1)
        x=self.norm(h)*(1+jnp.tanh(gamma[:,None]))+beta[:,None]
        return h+self.ffn2(nnx.silu(self.ffn1(x)))


class DeterministicCoarse(nnx.Module):
    """g → learned512 queries/templates → five small conditional point FFNs."""
    def __init__(self,seed=6125):
        r=nnx.Rngs(params=seed);i=jnp.arange(512,dtype=jnp.float32)
        y=1-2*(i+.5)/512;theta=i*jnp.pi*(3-jnp.sqrt(5.));radius=jnp.sqrt(1-y*y)
        template=jnp.stack((.45*radius*jnp.cos(theta),.18*y,.22*radius*jnp.sin(theta)),-1)
        self.template=nnx.Param(template);self.queries=nnx.Param(jax.random.normal(r.params(),(512,128))*.1)
        self.template_projection=nnx.Linear(3,128,rngs=r);self.g_norm=nnx.LayerNorm(128,rngs=r)
        self.global_projection=nnx.Linear(128,128,rngs=r)
        self.blocks=nnx.List([ConditionalPointBlock(r) for _ in range(5)])
        self.out_norm=nnx.LayerNorm(128,rngs=r)
        self.coordinates=nnx.Linear(128,3,kernel_init=jax.nn.initializers.normal(.005),rngs=r)
    def __call__(self,g):
        condition=nnx.silu(self.global_projection(self.g_norm(g)))
        h=self.queries[...][None]+self.template_projection(self.template[...])[None]+condition[:,None]
        for block in self.blocks:h=block(h,condition)
        return self.template[...][None]+self.coordinates(self.out_norm(h))


def nearest_parent_neighbors(p,k=16):
    # At most2048 parents; this is not a16K×16K training-loss allocation.
    d=jnp.square(p[:,:,None]-p[:,None]).sum(-1)
    _,indices=jax.lax.top_k(-jax.lax.stop_gradient(d),k)
    return indices


class LocalRefiner(nnx.Module):
    """Preserve each parent and predict factor−1 local children from geometry.

    KNN16 pooling is permutation invariant. Parent-major output groups are
    equivariant to parent permutations away from distance ties. Input includes
    only the coarse XYZ; GT fine points never enter this forward.
    """
    def __init__(self,factor=4,seed=7125):
        r=nnx.Rngs(params=seed);self.factor=factor
        self.neighbor1=nnx.Linear(3,64,rngs=r);self.neighbor2=nnx.Linear(64,128,rngs=r)
        self.center=nnx.Linear(3,128,rngs=r)
        self.norm=nnx.LayerNorm(128,rngs=r)
        self.child1=nnx.Linear(134,128,rngs=r);self.child2=nnx.Linear(128,128,rngs=r)
        self.offset=nnx.Linear(128,3,kernel_init=jax.nn.initializers.normal(.005),rngs=r)
        angle=2*jnp.pi*jnp.arange(factor-1)/(factor-1)
        self.grid=nnx.Variable(.35*jnp.stack((jnp.cos(angle),jnp.sin(angle)),-1))
    def __call__(self,parents):
        b,n,_=parents.shape;k=min(16,n);indices=nearest_parent_neighbors(parents,k)
        neighbors=jax.vmap(lambda p,ix:p[ix])(parents,indices)
        relative=neighbors-parents[:,:,None]
        # Half the local neighborhood RMS radius; all source coordinates remain native.
        scale=jnp.maximum(jnp.sqrt(jnp.square(relative).sum(-1).mean(-1,keepdims=True))*.5,.002)
        local=self.neighbor2(nnx.silu(self.neighbor1(relative/scale[:,:,None])))
        h=self.norm(local.max(2)+self.center(parents))
        f=self.factor-1;grid=jnp.broadcast_to(self.grid[...],(b,n,f,2))
        feat=jnp.concatenate((jnp.broadcast_to(h[:,:,None],(b,n,f,128)),
                              jnp.broadcast_to(parents[:,:,None],(b,n,f,3)),grid,
                              jnp.broadcast_to(scale[:,:,None],(b,n,f,1))),-1)
        delta=self.offset(nnx.silu(self.child2(nnx.silu(self.child1(feat)))))
        base=jnp.stack((grid[...,0],jnp.zeros_like(grid[...,0]),grid[...,1]),-1)
        children=parents[:,:,None]+scale[:,:,None]*(base+.75*jnp.tanh(delta))
        return jnp.concatenate((parents[:,:,None],children),axis=2).reshape(b,n*self.factor,3)


def nonlearned_upsample(parents,factor=4):
    ix=nearest_parent_neighbors(parents,min(factor,parents.shape[1]))
    near=jax.vmap(lambda p,i:p[i])(parents,ix)[:,:,1:factor]
    extra=parents[:,:,None]+(near-parents[:,:,None])/3
    return jnp.concatenate((parents[:,:,None],extra),2).reshape(len(parents),-1,3)
