"""Genuine partial-only2048 control; no generated coarse cloud enters inference."""
import jax
import jax.numpy as jnp
from flax import nnx
from models.e6_rfnet import PointBranch
from models.overnight_diagnostics import exact_squared_chamfer


class PartialOnly(nnx.Module):
    def __init__(self,seed=66077):
        self.kind='PARTIAL';self.factor=4;r=nnx.Rngs(params=seed)
        self.partial_features=PointBranch(r);self.global_projection=nnx.Linear(64,64,rngs=r)
        self.queries=nnx.Param(jax.random.normal(r.params(),(512,64))*.1)
        i=jnp.arange(512,dtype=jnp.float32);y=1-2*(i+.5)/512;angle=i*jnp.pi*(3-jnp.sqrt(5.));rad=jnp.sqrt(1-y*y)
        self.template=nnx.Param(jnp.stack((.45*rad*jnp.cos(angle),.18*y,.22*rad*jnp.sin(angle)),-1))
        self.norms=nnx.List([nnx.LayerNorm(64,rngs=r) for _ in range(3)])
        self.ffn1=nnx.List([nnx.Linear(64,128,rngs=r) for _ in range(3)]);self.ffn2=nnx.List([nnx.Linear(128,64,rngs=r) for _ in range(3)])
        self.coordinates=nnx.Linear(64,3,kernel_init=jax.nn.initializers.normal(.005),rngs=r)
        self.child1=nnx.Linear(69,64,rngs=r);self.child2=nnx.Linear(64,64,rngs=r);self.child_offset=nnx.Linear(64,3,kernel_init=jax.nn.initializers.normal(.005),rngs=r)
        self.key=nnx.Variable(jax.random.PRNGKey(66078));self.updates=nnx.Variable(jnp.asarray(0,jnp.int32));self.presentations=nnx.Variable(jnp.asarray(0,jnp.int32))

    def __call__(self,p,mask,detach_partial=False):
        p=jnp.where(mask[...,None],p,0.);origin=p.sum(1,keepdims=True)/jnp.maximum(mask.sum(1)[:,None,None],1)
        feature=self.partial_features(p,mask,origin);g=feature.sum(1)/jnp.maximum(mask.sum(1)[:,None],1)
        if detach_partial:g=jax.lax.stop_gradient(g)
        h=self.queries[...][None]+nnx.silu(self.global_projection(g))[:,None]
        for norm,f1,f2 in zip(self.norms,self.ffn1,self.ffn2):h=h+f2(nnx.silu(f1(norm(h))))
        parents=origin+self.template[...][None]+self.coordinates(h)
        b=len(p);grid=jnp.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
        feat=jnp.concatenate((jnp.broadcast_to(h[:,:,None],(b,512,4,64)),jnp.broadcast_to((parents-origin)[:,:,None],(b,512,4,3)),jnp.broadcast_to(grid,(b,512,4,2))),-1)
        delta=self.child_offset(nnx.silu(self.child2(nnx.silu(self.child1(feat)))))
        return (parents[:,:,None]+.025*delta).reshape(b,2048,3)

    def loss(self,unused_coarse,p,mask,y,detach_partial=False):return exact_squared_chamfer(self(p,mask,detach_partial),y)


partial_predict=nnx.jit(lambda m,p,mask:m(p,mask))
