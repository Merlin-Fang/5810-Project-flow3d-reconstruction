"""E4 joint 512-point conditional FM. Historical model modules are untouched."""
import jax
import jax.numpy as jnp
from flax import nnx
from .transenc_fm import MultiHeadSelfAttention, TimeEmbedding


class FrozenParameter(nnx.Variable):
    """Observation/seed parameters explicitly excluded from nnx.Param optimization."""


def freeze(module):
    for path,value in list(nnx.iter_graph(module)):
        if isinstance(value,nnx.Param):
            parent=module
            for key in path[:-1]:parent=parent[key] if isinstance(key,int) else getattr(parent,key)
            value=FrozenParameter(jax.lax.stop_gradient(value[...]))
            if isinstance(path[-1],int):parent[path[-1]]=value
            else:setattr(parent,path[-1],value)
    assert not jax.tree.leaves(nnx.state(module,nnx.Param))
    return module


def safe_attention(logits,mask):
    valid=mask[:,None,None,:]
    weights=jax.nn.softmax(jnp.where(valid,logits,jnp.finfo(logits.dtype).min),axis=-1)
    weights=weights*valid
    return weights/jnp.maximum(weights.sum(-1,keepdims=True),1e-12)


class CrossAttention(nnx.Module):
    def __init__(self,dim,heads,rngs):
        self.heads,self.head_dim=heads,dim//heads
        self.q=nnx.Linear(dim,dim,rngs=rngs)
        self.kv=nnx.Linear(dim,2*dim,use_bias=False,rngs=rngs)
        self.proj=nnx.Linear(dim,dim,rngs=rngs)

    def __call__(self,x,memory,mask):
        b,n,d=x.shape;length=memory.shape[1]
        q=self.q(x).reshape(b,n,self.heads,self.head_dim)
        kv=self.kv(memory).reshape(b,length,2,self.heads,self.head_dim)
        weights=safe_attention(jnp.einsum('bnhd,blhd->bhnl',q,kv[:,:,0])*self.head_dim**-.5,mask)
        result=jnp.einsum('bhnl,blhd->bnhd',weights,kv[:,:,1]).reshape(b,n,d)
        return self.proj(result)*jnp.any(mask,axis=-1)[:,None,None]


class MemoryProjection(nnx.Module):
    def __init__(self,dim,rngs):
        self.features=nnx.Linear(128,dim,rngs=rngs)
        self.xyz1=nnx.Linear(3,dim,rngs=rngs)
        self.xyz2=nnx.Linear(dim,dim,rngs=rngs)
        self.types=nnx.Param(jax.random.normal(rngs.params(),(2,dim))*.02)
        self.norm=nnx.LayerNorm(dim,rngs=rngs)

    def __call__(self,memory,kinds):
        return self.norm(self.features(memory[...,3:])+self.xyz2(nnx.silu(self.xyz1(memory[...,:3])))+self.types[...][kinds])


class SeedBlock(nnx.Module):
    def __init__(self,dim,rngs):
        self.norm1=nnx.LayerNorm(dim,rngs=rngs)
        self.self_attention=MultiHeadSelfAttention(dim,4,rngs)
        self.norm2=nnx.LayerNorm(dim,rngs=rngs)
        self.cross=CrossAttention(dim,4,rngs)
        self.norm3=nnx.LayerNorm(dim,rngs=rngs)
        self.ffn1=nnx.Linear(dim,2*dim,rngs=rngs)
        self.ffn2=nnx.Linear(2*dim,dim,rngs=rngs)

    def __call__(self,h,memory,mask):
        h=h+self.self_attention(self.norm1(h))
        h=h+self.cross(self.norm2(h),memory,mask)
        return h+self.ffn2(nnx.silu(self.ffn1(self.norm3(h))))


class SeedPredictor(nnx.Module):
    """Features returned to FM are on the coordinate-supervised path, not a side head."""
    def __init__(self,seed=51,dim=128):
        rngs=nnx.Rngs(params=seed)
        self.queries=nnx.Param(jax.random.normal(rngs.params(),(64,dim))*.1)
        self.global_projection=nnx.Linear(128,dim,rngs=rngs)
        self.memory=MemoryProjection(dim,rngs)
        self.blocks=nnx.List([SeedBlock(dim,rngs) for _ in range(3)])
        self.feature_norm=nnx.LayerNorm(dim,rngs=rngs)
        self.coordinates=nnx.Linear(dim,3,kernel_init=jax.nn.initializers.normal(.02),rngs=rngs)

    def __call__(self,g,observed,observed_mask):
        memory=self.memory(observed,jnp.zeros(observed.shape[:2],dtype=jnp.int32))
        h=jnp.broadcast_to(self.queries[...][None],(len(g),64,128))+self.global_projection(g)[:,None]
        for block in self.blocks:h=block(h,memory,observed_mask)
        features=self.feature_norm(h)
        return jnp.concatenate((self.coordinates(features),features),axis=-1)


class VelocityBlock(nnx.Module):
    def __init__(self,dim,rngs):
        self.generated_norm=nnx.LayerNorm(dim,rngs=rngs)
        self.modulation=nnx.Linear(dim,2*dim,rngs=rngs)
        self.generated=MultiHeadSelfAttention(dim,4,rngs)
        self.spatial_norm=nnx.LayerNorm(dim,rngs=rngs)
        self.spatial=CrossAttention(dim,4,rngs)
        self.ffn_norm=nnx.LayerNorm(dim,rngs=rngs)
        self.ffn1=nnx.Linear(dim,2*dim,rngs=rngs)
        self.ffn2=nnx.Linear(2*dim,dim,rngs=rngs)

    def __call__(self,h,c,memory,mask):
        scale,shift=jnp.split(self.modulation(c),2,axis=-1)
        h=h+self.generated(self.generated_norm(h)*(1+scale[:,None])+shift[:,None])
        h=h+self.spatial(self.spatial_norm(h),memory,mask)
        return h+self.ffn2(nnx.silu(self.ffn1(self.ffn_norm(h))))


def select_memory(arm,observed,observed_mask,whole):
    b=len(observed)
    if arm=='C0':return jnp.zeros((b,1,131),observed.dtype),jnp.zeros((b,1),bool),jnp.zeros((b,1),jnp.int32)
    if arm=='C1':return observed,observed_mask,jnp.zeros(observed.shape[:2],jnp.int32)
    if arm=='C2':return whole,jnp.ones(whole.shape[:2],bool),jnp.ones(whole.shape[:2],jnp.int32)
    if arm=='C3':return jnp.concatenate((observed,whole),1),jnp.concatenate((observed_mask,jnp.ones(whole.shape[:2],bool)),1),jnp.concatenate((jnp.zeros(observed.shape[:2],jnp.int32),jnp.ones(whole.shape[:2],jnp.int32)),1)
    raise ValueError(arm)


def training_path(target,noise_key,time_key,order_key):
    """Independent pairing via fresh target permutations; shared time per whole cloud."""
    b,n,_=target.shape
    order=jax.random.permutation(order_key,jnp.broadcast_to(jnp.arange(n),(b,n)),axis=1,independent=True)
    endpoint=jnp.take_along_axis(target,order[...,None],axis=1)
    source=jax.random.normal(noise_key,target.shape)
    t=jax.random.uniform(time_key,(b,1,1))
    return source,t,(1-t)*source+t*endpoint,endpoint-source,endpoint,order


class CoarseFM(nnx.Module):
    def __init__(self,config):
        self.arm=config.arm;dim=128;rngs=nnx.Rngs(params=config.seed)
        self.input=nnx.Linear(3,dim,rngs=rngs)
        self.global_projection=nnx.Linear(128,dim,rngs=rngs)
        self.time=TimeEmbedding(128,dim,rngs)
        self.memory=MemoryProjection(dim,rngs)
        self.blocks=nnx.List([VelocityBlock(dim,rngs) for _ in range(3)])
        self.out_norm=nnx.LayerNorm(dim,rngs=rngs)
        self.out=nnx.Linear(dim,3,rngs=rngs)
        self.rngs=nnx.Rngs(noise=40001,time=40002,order=40003)

    def conditioning(self,g,observed,observed_mask,whole,drop_spatial=False):
        memory,mask,kinds=select_memory(self.arm,observed,observed_mask,whole)
        if self.arm=='C0':encoded=jnp.zeros((*memory.shape[:2],128),memory.dtype)
        else:encoded=self.memory(memory,kinds)
        mask=mask & ~jnp.asarray(drop_spatial)
        return g,encoded,mask

    def velocity(self,x,t,g,memory,mask):
        h=self.input(x);c=self.global_projection(g)+self.time(t.reshape(len(x)))
        for block in self.blocks:h=block(h,c,memory,mask)
        return self.out(self.out_norm(h))

    def __call__(self,g,observed,observed_mask,whole,targets):
        if targets.shape[1:]!=(512,3):raise ValueError('E4 requires exactly 512 coarse target XYZ points')
        _,t,x,u,_,_=training_path(targets,self.rngs.noise(),self.rngs.time(),self.rngs.order())
        condition=self.conditioning(g,observed,observed_mask,whole)
        return jnp.mean(jnp.square(self.velocity(x,t,*condition)-u))


@nnx.jit(static_argnames=('steps',))
def sample(model,g,observed,observed_mask,whole,key,*,steps=50,drop_spatial=False):
    condition=model.conditioning(g,observed,observed_mask,whole,drop_spatial)
    source=jax.random.normal(key,(len(g),512,3))
    def advance(x,index):
        t=jnp.full((len(g),),index/steps)
        return x+model.velocity(x,t,*condition)/steps,None
    return jax.lax.scan(advance,source,jnp.arange(steps))[0]


def seed_loss(predicted,target):
    d2=jnp.square(predicted[:,:,:3][:,:,None]-target[:,None]).sum(-1)
    return .5*(d2.min(-1).mean()+d2.min(-2).mean())
