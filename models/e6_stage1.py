"""E6 isolated live-encoder Stage-1 models and mathematically explicit DDPM.

Historical model implementations are imported unchanged. Inference never takes GT.
"""
from functools import partial
import json
from pathlib import Path
import jax
import jax.numpy as jnp
from flax import nnx
from ml_collections import ConfigDict
from models.ca_enc_fm import Encoder
from models.coarse_conditioning_fm import CoarseFM, training_path
from models.overnight_diagnostics import DeterministicCoarse, exact_squared_chamfer

ROOT=Path(__file__).resolve().parents[1]
ENCODER_RUN=ROOT/'runs/car_fm_capacity_baseline_20261011_174741_628752'
ENCODER_CP=ENCODER_RUN/'checkpoints/best/60000/default'


def build_encoder(restore=True):
    c=json.loads((ENCODER_RUN/'config.json').read_text())
    enc=Encoder(3,128,ConfigDict(c['encoder']),nnx.Rngs(0))
    if restore:
        import orbax.checkpoint as ocp
        target={'model':{'encoder':nnx.state(enc,nnx.Param)}}
        cp=ocp.PyTreeCheckpointer()
        try:
            state=cp.restore(ENCODER_CP,args=ocp.args.PyTreeRestore(item=target,partial_restore=True,
                 restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
            nnx.update(enc,state['model']['encoder'])
        finally:cp.close()
    return enc


def diffusion_schedule():
    beta=jnp.linspace(1e-4,.02,1000,dtype=jnp.float32)
    alpha=1-beta;abar=jnp.cumprod(alpha);previous=jnp.concatenate((jnp.ones(1),abar[:-1]))
    var=beta*(1-previous)/(1-abar)
    return beta,alpha,abar,previous,var


def forward_noise(clean,eps,t):
    abar=diffusion_schedule()[2][t].reshape((-1,1,1))
    return jnp.sqrt(abar)*clean+jnp.sqrt(1-abar)*eps


def clean_from_epsilon(x,eps,t):
    abar=diffusion_schedule()[2][t].reshape((-1,1,1))
    return (x-jnp.sqrt(1-abar)*eps)/jnp.sqrt(abar)


def ddim_step(x,eps,t,previous_t):
    abar=diffusion_schedule()[2]
    a=abar[t];p=jnp.where(previous_t<0,1.,abar[jnp.maximum(previous_t,0)])
    clean=(x-jnp.sqrt(1-a)*eps)/jnp.sqrt(a)
    return jnp.sqrt(p)*clean+jnp.sqrt(1-p)*eps


def ddpm_step(x,eps,t,key):
    beta,alpha,abar,previous,var=diffusion_schedule()
    # Standard epsilon-parameterized posterior mean, fixed posterior variance.
    mean=(x-beta[t]/jnp.sqrt(1-abar[t])*eps)/jnp.sqrt(alpha[t])
    return mean+jnp.where(t>0,jnp.sqrt(var[t]),0.)*jax.random.normal(key,x.shape)


class Stage1(nnx.Module):
    def __init__(self,kind,restore_encoder=True):
        self.kind=kind;self.encoder=build_encoder(restore_encoder)
        self.decoder=(DeterministicCoarse(seed=6125) if kind=='DET' else CoarseFM(ConfigDict(dict(arm='C0',seed=0))))
        self.key=nnx.Variable(jax.random.PRNGKey(66001))
        self.updates=nnx.Variable(jnp.asarray(0,jnp.int32))
        self.presentations=nnx.Variable(jnp.asarray(0,jnp.int32))

    def global_feature(self,partial,mask):
        # Sanitize padding before any pointwise operation. Retain exact original readout.
        partial=jnp.where(mask[...,None],partial,0.)
        return self.encoder(partial,mask=mask).mean(1)

    def field(self,x,t,g):
        return self.decoder.velocity(x,t,g,jnp.zeros((len(x),1,128),x.dtype),jnp.zeros((len(x),1),bool))

    def loss_from_global(self,g,y,key):
        if self.kind=='DET':return exact_squared_chamfer(self.decoder(g),y)
        noise_key,time_key,order_key=jax.random.split(key,3)
        if self.kind=='FM':
            _,t,x,u,_,_=training_path(y,noise_key,time_key,order_key)
            return jnp.mean(jnp.square(self.field(x,t,g)-u))
        order=jax.random.permutation(order_key,jnp.broadcast_to(jnp.arange(512),(len(y),512)),axis=1,independent=True)
        clean=jnp.take_along_axis(y,order[...,None],axis=1)
        eps=jax.random.normal(noise_key,clean.shape)
        t=jax.random.randint(time_key,(len(y),),0,1000)
        x=forward_noise(clean,eps,t)
        return jnp.mean(jnp.square(self.field(x,t/999.,g)-eps))

    def loss(self,p,mask,y,key):
        return self.loss_from_global(self.global_feature(p,mask),y,key)


@partial(nnx.jit,static_argnames=('steps','sampler'))
def predict(model,p,mask,key,*,steps=50,sampler='primary'):
    g=model.global_feature(p,mask)
    if model.kind=='DET':return model.decoder(g)
    source=jax.random.normal(key,(len(p),512,3))
    if model.kind=='FM':
        def advance(x,i):return x+model.field(x,jnp.full((len(p),),i/steps),g)/steps,None
        return jax.lax.scan(advance,source,jnp.arange(steps))[0]
    if sampler=='ddpm':
        assert steps==1000
        def advance(x,t):
            eps=model.field(x,jnp.full((len(p),),t/999.),g)
            return ddpm_step(x,eps,t,jax.random.fold_in(key,t+1)),None
        return jax.lax.scan(advance,source,jnp.arange(999,-1,-1))[0]
    assert sampler in ['primary','ddim'] and steps in [50,100]
    times=jnp.rint(jnp.linspace(999,0,steps)).astype(jnp.int32)
    previous=jnp.concatenate((times[1:],jnp.array([-1],jnp.int32)))
    def advance(x,ts):
        t,prev=ts;eps=model.field(x,jnp.full((len(p),),t/999.),g)
        return ddim_step(x,eps,t,prev),None
    return jax.lax.scan(advance,source,(times,previous))[0]
