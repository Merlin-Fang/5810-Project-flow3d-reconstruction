"""RFNet-inspired, single-resolution JAX adaptation. Not upstream PDR RFNet.

Masked discrete kNN selects neighborhoods; gathered coordinates/features retain
piecewise derivatives. Corrected parents are bases for every final child.
"""
import jax
import jax.numpy as jnp
from flax import nnx
from models.overnight_diagnostics import exact_squared_chamfer


def knn(query,reference,valid,k=16):
    # Bound production sizes to512/2048. No16K squared tensor.
    distance=jnp.square(jax.lax.stop_gradient(query)[:,:,None]-jax.lax.stop_gradient(reference)[:,None]).sum(-1)
    distance=jnp.where(valid[:,None],distance,jnp.inf)
    negative,indices=jax.lax.top_k(-distance,min(k,reference.shape[1]))
    return indices,jnp.isfinite(negative)


def gather(x,indices):return jax.vmap(lambda a,i:a[i])(x,indices)


class PointBranch(nnx.Module):
    def __init__(self,rngs):
        self.local1=nnx.Linear(3,64,rngs=rngs);self.local2=nnx.Linear(64,64,rngs=rngs)
        self.center=nnx.Linear(3,64,rngs=rngs);self.norm=nnx.LayerNorm(64,rngs=rngs)
    def __call__(self,x,valid,origin):
        indices,exists=knn(x,x,valid)
        relative=gather(x,indices)-x[:,:,None]
        feature=self.local2(nnx.silu(self.local1(relative)))
        pooled=jnp.max(jnp.where(exists[...,None],feature,-1e20),axis=2)
        pooled=jnp.where(jnp.any(exists,axis=-1,keepdims=True),pooled,0.)
        return self.norm(pooled+self.center(x-origin))*valid[...,None]


class RFNet(nnx.Module):
    def __init__(self,factor=4,scale=.05,seed=66077):
        self.kind='RF';self.factor=factor;self.scale=scale;r=nnx.Rngs(params=seed)
        self.coarse_features=PointBranch(r);self.partial_features=PointBranch(r)
        self.transfer1=nnx.Linear(131,64,rngs=r);self.transfer2=nnx.Linear(64,64,rngs=r)
        self.transfer_weight=nnx.Linear(64,1,use_bias=False,rngs=r)
        self.fusion1=nnx.Linear(128,128,rngs=r);self.fusion2=nnx.Linear(128,128,rngs=r)
        self.fusion_norm=nnx.LayerNorm(128,rngs=r)
        self.correction=nnx.Linear(128,3,kernel_init=jax.nn.initializers.normal(.005),rngs=r)
        if factor==4:
            self.child1=nnx.Linear(133,128,rngs=r);self.child2=nnx.Linear(128,128,rngs=r)
            self.child_offset=nnx.Linear(128,3,kernel_init=jax.nn.initializers.normal(.005),rngs=r)
        self.key=nnx.Variable(jax.random.PRNGKey(66078));self.updates=nnx.Variable(jnp.asarray(0,jnp.int32));self.presentations=nnx.Variable(jnp.asarray(0,jnp.int32))

    def features(self,coarse,partial,mask,detach_partial=False):
        partial=jnp.where(mask[...,None],partial,0.)
        origin=coarse.mean(1,keepdims=True);c=self.coarse_features(coarse,jnp.ones(coarse.shape[:2],bool),origin)
        p=self.partial_features(partial,mask,origin)
        if detach_partial:p=jax.lax.stop_gradient(p)
        indices,exists=knn(coarse,partial,mask)
        rel=gather(partial,indices)-coarse[:,:,None]
        tiled=jnp.broadcast_to(c[:,:,None],(*indices.shape,64))
        values=self.transfer2(nnx.silu(self.transfer1(jnp.concatenate((tiled,gather(p,indices),rel),-1))))
        logits=self.transfer_weight(nnx.silu(values))[...,0]
        weights=jax.nn.softmax(jnp.where(exists,logits,-1e20),axis=-1)*exists
        weights=weights/jnp.maximum(weights.sum(-1,keepdims=True),1e-12)
        transferred=(values*weights[...,None]).sum(2)
        return self.fusion_norm(self.fusion2(nnx.silu(self.fusion1(jnp.concatenate((c,transferred),-1)))))

    def expand(self,coarse,corrected,h,bypass_correction=False):
        if self.factor==1:return coarse if bypass_correction else corrected
        parents=coarse if bypass_correction else corrected
        grid=jnp.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]],dtype=coarse.dtype)
        b,n,_=coarse.shape
        feat=jnp.concatenate((jnp.broadcast_to(h[:,:,None],(b,n,4,128)),
             jnp.broadcast_to((parents-coarse.mean(1,keepdims=True))[:,:,None],(b,n,4,3)),jnp.broadcast_to(grid,(b,n,4,2))),-1)
        child=self.child_offset(nnx.silu(self.child2(nnx.silu(self.child1(feat)))))
        # .5 =1/sqrt(expansion4), following upstream child displacement convention.
        return (parents[:,:,None]+self.scale*.5*child).reshape(b,2048,3)

    def forward(self,coarse,partial,mask,bypass_correction=False,detach_partial=False):
        h=self.features(coarse,partial,mask,detach_partial)
        raw=self.correction(h);corrected=coarse+self.scale*raw
        return corrected,self.expand(coarse,corrected,h,bypass_correction),raw

    def __call__(self,coarse,partial,mask):return self.forward(coarse,partial,mask)[:2]
    def loss(self,coarse,partial,mask,y,bypass_correction=False,detach_partial=False):
        _,final,_=self.forward(coarse,partial,mask,bypass_correction,detach_partial)
        return exact_squared_chamfer(final,y)


def production_step(m,opt,coarse,p,mask,y,*,poison=False):
    import optax
    value,grad=nnx.value_and_grad(lambda model:model.loss(coarse,p,mask,y))(m)
    if poison:grad=jax.tree.map(lambda x:x*jnp.nan,grad)
    norm=optax.tree.norm(grad);finite=jnp.isfinite(value)&jnp.isfinite(norm)
    def update(model,optimizer,gradient):
        optimizer.update(model,gradient);model.updates[...]+=1;model.presentations[...]+=len(coarse);model.key[...]=jax.random.split(model.key[...])[1]
    def skip(model,optimizer,gradient):pass
    nnx.cond(finite,update,skip,m,opt,grad)
    return value,norm,finite,grad


rf_train_step=nnx.jit(production_step,static_argnames=('poison',))
rf_predict=nnx.jit(lambda model,coarse,p,mask:model(coarse,p,mask))


def make_optimizer(model,updates):
    """Shared primary RFNet Adam schedule, also used by final production gates."""
    import optax
    schedule=optax.warmup_cosine_decay_schedule(init_value=0.,peak_value=1e-4,warmup_steps=100,decay_steps=updates,end_value=1e-5)
    return nnx.Optimizer(model,optax.chain(optax.clip_by_global_norm(1.),optax.adam(schedule)),wrt=nnx.Param),schedule
