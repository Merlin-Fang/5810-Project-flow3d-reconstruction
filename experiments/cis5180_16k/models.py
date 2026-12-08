"""Published architecture components, fresh initialization, no checkpoint reads.

PCN structure follows wentaoyuan/pcn (MIT); conditional latent heads are our
adaptation. E6 uses its existing encoder and C0 field, with generated N=2048.
"""
from functools import partial
import jax
import jax.numpy as jnp
from flax import nnx
from ml_collections import ConfigDict
from models.ca_enc_fm import Encoder
from models.coarse_conditioning_fm import CoarseFM,training_path
from .chamfer import chamfer


class MLP(nnx.Module):
    def __init__(self,dims,rngs,last_relu=False):
        self.layers=nnx.List([nnx.Linear(a,b,rngs=rngs) for a,b in zip(dims,dims[1:])]);self.last_relu=last_relu
    def __call__(self,x):
        for i,layer in enumerate(self.layers):
            x=layer(x)
            if i<len(self.layers)-1 or self.last_relu:x=nnx.relu(x)
        return x


def masked_max(x,mask):
    value=jnp.max(jnp.where(mask[...,None],x,-jnp.inf),axis=1)
    return jnp.where(jnp.any(mask,axis=1,keepdims=True),value,0.)


class PCNEncoder(nnx.Module):
    def __init__(self,rngs,input_dim=3):
        self.local=MLP([input_dim,128,256],rngs)
        self.global_mlp=MLP([512,512,1024],rngs)
    def __call__(self,x,mask):
        x=jnp.where(mask[...,None],x,0.);h=self.local(x)
        g=masked_max(h,mask)
        h=self.global_mlp(jnp.concatenate((h,jnp.broadcast_to(g[:,None],h.shape)),-1))
        return masked_max(h,mask)


class GaussianHead(nnx.Module):
    def __init__(self,din,rngs,latent=64):self.mlp=MLP([din,256,2*latent],rngs)
    def __call__(self,x):
        mu,lv=jnp.split(self.mlp(x),2,-1)
        return mu,jnp.clip(lv,-8.,6.)


def kl_diagonal(qm,ql,pm,pl):
    return .5*(pl-ql+(jnp.exp(ql)+jnp.square(qm-pm))*jnp.exp(-pl)-1.)


def normal(key,shape):
    return jax.vmap(lambda k:jax.random.normal(k,shape[1:]))(key) if key.ndim==2 else jax.random.normal(key,shape)


def gaussian(mu,lv,key):return mu+jnp.exp(.5*lv)*normal(key,mu.shape)


def counters(model,seed):
    model.key=nnx.Variable(jax.random.PRNGKey(seed+518064));model.updates=nnx.Variable(jnp.asarray(0,jnp.int32));model.presentations=nnx.Variable(jnp.asarray(0,jnp.int32))


class PCNCVAE(nnx.Module):
    def __init__(self,seed=0,latent=64):
        self.kind='cvae';self.latent=latent;r=nnx.Rngs(seed)
        self.encoder=PCNEncoder(r);self.prior=GaussianHead(1024,r,latent)
        self.posterior_encoder=PCNEncoder(r);self.posterior=GaussianHead(2048,r,latent)
        self.coarse_decoder=MLP([1024+latent,1024,1024,3072],r)
        self.folding_decoder=MLP([2+3+1024+latent,512,512,3],r)
        counters(self,seed)
    def condition(self,p,mask):return self.encoder(p,mask)
    def decode(self,c,z):
        context=jnp.concatenate((c,z),-1);coarse=self.coarse_decoder(context).reshape(-1,1024,3)
        a,b=jnp.meshgrid(jnp.linspace(-.05,.05,4),jnp.linspace(-.05,.05,4),indexing='xy')
        grid=jnp.stack((a.ravel(),b.ravel()),-1)
        center=jnp.repeat(coarse,16,axis=1)
        features=jnp.concatenate((jnp.broadcast_to(jnp.tile(grid,(1024,1)),(len(c),16384,2)),center,
            jnp.broadcast_to(context[:,None],(len(c),16384,1024+self.latent))),-1)
        fine=center+self.folding_decoder(features)
        return coarse,fine
    def posterior_parameters(self,c,gt):
        h=self.posterior_encoder(gt,jnp.ones(gt.shape[:2],bool))
        return self.posterior(jnp.concatenate((c,h),-1))
    def sample(self,p,mask,key):
        c=self.condition(p,mask);mu,lv=self.prior(c)
        return self.decode(c,gaussian(mu,lv,key))[1]
    def training_forward(self,p,mask,gt,key):
        c=self.condition(p,mask);pm,pl=self.prior(c);qm,ql=self.posterior_parameters(c,gt)
        coarse,fine=self.decode(c,gaussian(qm,ql,key))
        return coarse,fine,kl_diagonal(qm,ql,pm,pl),(pm,pl,qm,ql)
    def loss(self,p,mask,gt,key,config):
        assert gt.shape[1:]==(16384,3)
        coarse,fine,kld,parameters=self.training_forward(p,mask,gt,key)
        coarse_loss=chamfer(coarse,gt,**config['chamfer']);dense_loss=chamfer(fine,gt,**config['chamfer'])
        beta=config['kl_weight']*jnp.minimum(1.,(self.updates[...]+1)/config['kl_warmup'])
        pm,pl,qm,ql=parameters;kl=kld.sum(-1).mean()
        value=coarse_loss+config['dense_weight']*dense_loss+beta*kl
        return value,dict(coarse_cd=coarse_loss,dense_cd=dense_loss,kl_nats=kl,beta=beta,active_KL_dims=(kld.mean(0)>.01).sum(),
            prior_std=jnp.exp(.5*pl).mean(),posterior_std=jnp.exp(.5*ql).mean(),posterior_mean_abs=jnp.abs(qm).mean(),prior_mean_abs=jnp.abs(pm).mean())


class FM2048(nnx.Module):
    def __init__(self,seed=0):
        self.kind='fm';r=nnx.Rngs(seed+18001)
        self.encoder=Encoder(3,128,ConfigDict(dict(hidden_dim=128,num_layers=3,num_heads=4,num_slices=32)),r)
        self.decoder=CoarseFM(ConfigDict(dict(arm='C0',seed=seed+19001)))
        counters(self,seed+100)
    def condition(self,p,mask):return self.encoder(jnp.where(mask[...,None],p,0.),mask=mask).mean(1)
    def field(self,x,t,c):return self.decoder.velocity(x,t,c,jnp.zeros((len(x),1,128),x.dtype),jnp.zeros((len(x),1),bool))
    def loss(self,p,mask,target,key,config):
        assert target.shape[1:]==(2048,3)
        keys=jax.random.split(key,3);_,t,x,u,_,_=training_path(target,*keys)
        value=jnp.square(self.field(x,t,self.condition(p,mask))-u).mean()
        return value,dict(velocity_MSE=value)
    def sample(self,p,mask,key):
        c=self.condition(p,mask);source=normal(key,(len(p),2048,3))
        def advance(x,i):return x+self.field(x,jnp.full((len(x),),i/50),c)/50,None
        return jax.lax.scan(advance,source,jnp.arange(50))[0]


sample=nnx.jit(lambda model,p,mask,key:model.sample(p,mask,key))


def count(module):return int(sum(x.size for x in jax.tree.leaves(nnx.state(module,nnx.Param))))


def inventory(model):
    if model.kind=='cvae':
        rows={k:count(getattr(model,k)) for k in ['encoder','prior','posterior_encoder','posterior','coarse_decoder','folding_decoder']}
        rows.update(total_trainable=count(model),inference_active=count(model)-rows['posterior_encoder']-rows['posterior'],dormant=0)
    elif model.kind=='fm':
        from scripts.e6_common import active,leaves
        dormant=sum(v.size for p,v in leaves(nnx.state(model,nnx.Param)) if not active(p,'FM'))
        rows=dict(encoder=count(model.encoder),velocity_decoder_registered=count(model.decoder),velocity_decoder_active=count(model.decoder)-int(dormant),dormant=int(dormant),
            total_registered=count(model),total_trainable=count(model)-int(dormant),inference_active=count(model)-int(dormant))
    else:rows=dict(total_trainable=count(model),inference_active=count(model),dormant=0)
    return rows
