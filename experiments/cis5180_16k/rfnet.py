"""PDR-style dual-path, multi-scale RFNet JAX adaptation, not an exact port.

Preserves official16K hierarchy, local channel attention/feature transfer at
encoder+decoder scales, K8 feature propagation, global condition, and center +
8 child adaptive displacements. No folding grid or oracle coarse input.
Reference: Point_Diffusion_Refinement commit857fcd17 (Apache-2.0).
"""
import math
import jax
import jax.numpy as jnp
from flax import nnx
from .models import PCNEncoder,counters
from .geometry import gather,neighbors,pyramid
from .chamfer import chamfer


class MaskedGroupNorm(nnx.Module):
    """Torch-style per-example GN over spatial axes and channels/group.

Unlike BatchNorm it has no running state; padding is excluded from statistics.
"""
    def __init__(self,width,rngs,groups=32):
        self.groups=math.gcd(width,min(width,groups));self.width=width
        self.scale=nnx.Param(jnp.ones(width));self.bias=nnx.Param(jnp.zeros(width))
    def __call__(self,x,valid):
        shape=(*x.shape[:-1],self.groups,self.width//self.groups)
        h=x.reshape(shape);w=valid[...,None,None].astype(x.dtype)
        axes=tuple(range(1,h.ndim-2))+(h.ndim-1,)
        denom=jnp.maximum(w.sum(axis=axes,keepdims=True)*(self.width//self.groups),1.)
        mean=(h*w).sum(axis=axes,keepdims=True)/denom
        variance=(jnp.square(h-mean)*w).sum(axis=axes,keepdims=True)/denom
        h=((h-mean)*jax.lax.rsqrt(variance+1e-5)).reshape(x.shape)
        return (h*self.scale[...]+self.bias[...])*valid[...,None]


class NormMLP(nnx.Module):
    def __init__(self,dims,rngs):
        self.layers=nnx.List([nnx.Linear(a,b,rngs=rngs) for a,b in zip(dims,dims[1:])])
        self.norms=nnx.List([MaskedGroupNorm(b,rngs) for b in dims[1:]])
    def __call__(self,x,mask):
        for layer,norm in zip(self.layers,self.norms):x=nnx.relu(norm(layer(x),mask))
        return x


def grouped_features(qxyz,rxyz,rfeat,ix,valid,geometry_dims):
    xyz=gather(rxyz,ix);center=jnp.broadcast_to(qxyz[:,:,None],xyz.shape)
    if geometry_dims==11:
        d2=jnp.square(xyz-center).sum(-1,keepdims=True)
        reciprocal=jnp.where(valid[...,None],1/(d2+1e-8),0.)
        weight=reciprocal/jnp.maximum(reciprocal.sum(2,keepdims=True),1e-30)
        return jnp.concatenate((gather(rfeat,ix),d2,weight,xyz,xyz-center,center),-1)
    return jnp.concatenate((gather(rfeat,ix),xyz-center,xyz,center),-1)


class LocalAttention(nnx.Module):
    def __init__(self,query_dim,reference_dim,width,rngs,depth=2,geometry_dims=9):
        self.geometry_dims=geometry_dims
        qwidth=max(query_dim,32);kwidth=max(reference_dim+geometry_dims,32);inter=min(qwidth+kwidth,width)
        self.values=NormMLP([reference_dim+geometry_dims]+[width]*depth,rngs)
        self.query=nnx.Linear(query_dim,qwidth,rngs=rngs)
        self.key=nnx.Linear(reference_dim+geometry_dims,kwidth,rngs=rngs)
        self.weight_input_norm=MaskedGroupNorm(qwidth+kwidth,rngs)
        self.weight_hidden=nnx.Linear(qwidth+kwidth,inter,rngs=rngs)
        self.weight_hidden_norm=MaskedGroupNorm(inter,rngs)
        self.weight_out=nnx.Linear(inter,width,rngs=rngs)
        self.value_out=NormMLP([width,width],rngs)
    def __call__(self,qxyz,rxyz,qfeat,rfeat,ix,valid):
        features=grouped_features(qxyz,rxyz,rfeat,ix,valid,self.geometry_dims)
        value=self.value_out(self.values(features,valid),valid)
        projected=self.query(qfeat);query=jnp.broadcast_to(projected[:,:,None],(*ix.shape,projected.shape[-1]))
        h=self.weight_input_norm(nnx.relu(jnp.concatenate((query,self.key(features)),-1)),valid)
        h=self.weight_hidden_norm(nnx.relu(self.weight_hidden(h)),valid)
        logits=self.weight_out(h)
        weight=jax.nn.softmax(jnp.where(valid[...,None],logits,-1e30),axis=2)*valid[...,None]
        weight=weight/jnp.maximum(weight.sum(2,keepdims=True),1e-12)
        return (value*weight).sum(2)


class SetAbstraction(nnx.Module):
    def __init__(self,din,dout,rngs,condition=False):
        self.attention=LocalAttention(din,din,dout,rngs,depth=3)
        self.skip=nnx.Linear(din,dout,rngs=rngs);self.norm=MaskedGroupNorm(dout,rngs)
        self.condition=nnx.Linear(1024,dout,rngs=rngs) if condition else None
    def __call__(self,xyz,mask,features,next_xyz,next_mask,subset,radius,global_feature=None):
        ix,exists,_=neighbors(next_xyz,xyz,mask,32,radius,next_mask)
        query=gather(features,subset)
        h=self.attention(next_xyz,xyz,query,features,ix,exists)+self.skip(query)
        if self.condition is not None:h=h+self.condition(global_feature)[:,None]
        return nnx.relu(self.norm(h,next_mask))


class FeatureTransfer(nnx.Module):
    def __init__(self,qdim,rdim,outdim,rngs):self.attention=LocalAttention(qdim,rdim,outdim,rngs)
    def __call__(self,qxyz,rxyz,qmask,rmask,qfeat,rfeat,radius):
        ix,valid,_=neighbors(qxyz,rxyz,rmask,32,radius,qmask)
        return self.attention(qxyz,rxyz,qfeat,rfeat,ix,valid)


class FeaturePropagation(nnx.Module):
    def __init__(self,skip_dim,low_dim,out_dim,rngs,condition=False):
        self.adaptive=LocalAttention(skip_dim,low_dim,out_dim,rngs,depth=2,geometry_dims=11)
        self.mlp=NormMLP([skip_dim+out_dim+3,out_dim,out_dim],rngs)
        self.condition=nnx.Linear(1024,out_dim,rngs=rngs) if condition else None
    def __call__(self,hi,lo,hi_mask,lo_mask,skip,low,global_feature=None):
        ix,valid,_=neighbors(hi,lo,lo_mask,8,query_mask=hi_mask)
        up=self.adaptive(hi,lo,skip,low,ix,valid)
        h=self.mlp(jnp.concatenate((up,skip,hi),-1),hi_mask)
        if self.condition is not None:h=h+self.condition(global_feature)[:,None]
        return nnx.relu(h)*hi_mask[...,None]


def adaptive_children(coarse,displacement,scale=.001,factor=8):
    corrected=coarse+scale*displacement[...,:3]
    child=displacement[...,3:].reshape(*coarse.shape[:2],factor,3)
    return corrected,(corrected[:,:,None]+scale/math.sqrt(factor)*child).reshape(len(coarse),-1,3)


class RFNet16K(nnx.Module):
    def __init__(self,seed=0,scale=.001):
        self.kind='rfnet';r=nnx.Rngs(seed+27001);self.scale=scale
        self.coarse_stem=nnx.Linear(3,32,rngs=r);self.partial_stem=nnx.Linear(4,32,rngs=r)
        self.global_encoder=PCNEncoder(r,input_dim=4)
        mw=[32,64,128,256,512];pw=[32,32,64,64,128];maps=[32,32,64,64]
        md=[128,128,256,256,512];pd=[32,32,64,64,128];dm=[32,32,64,64,128]
        self.partial_SA=nnx.List([SetAbstraction(pw[i],pw[i+1],r) for i in range(4)])
        self.encoder_transfer=nnx.List([FeatureTransfer(mw[i],pw[i],maps[i],r) for i in range(4)])
        self.coarse_SA=nnx.List([SetAbstraction(mw[i]+maps[i],mw[i+1],r,True) for i in range(4)])
        self.partial_FP=nnx.List([FeaturePropagation(pw[i],pd[i+1],pd[i],r) for i in range(4)])
        self.decoder_transfer=nnx.List([FeatureTransfer(md[i],pd[i],dm[i],r) for i in range(5)])
        self.coarse_FP=nnx.List([FeaturePropagation(mw[i],md[i+1]+dm[i+1],md[i],r,True) for i in range(4)])
        self.output_hidden=NormMLP([128+32+3,128],r);self.displacement=nnx.Linear(128,27,rngs=r)
        counters(self,seed+200)
    def forward(self,coarse,partial,mask):
        assert coarse.shape[1:]==(2048,3) and partial.shape[1:]==(2048,3)
        partial=jnp.where(mask[...,None],partial,0.);cm=jnp.ones(coarse.shape[:2],bool)
        cx,cv,ci=pyramid(coarse,cm);px,pv,pi=pyramid(partial,mask)
        pinput=jnp.concatenate((partial,mask[...,None].astype(partial.dtype)),-1)
        global_feature=self.global_encoder(pinput,mask)
        ch=[self.coarse_stem(coarse)];ph=[self.partial_stem(pinput)*mask[...,None]]
        radii=[.1,.2,.4,.8,1.6]
        for i in range(4):
            ph.append(self.partial_SA[i](px[i],pv[i],ph[i],px[i+1],pv[i+1],pi[i],radii[i]))
            transfer=self.encoder_transfer[i](cx[i],px[i],cv[i],pv[i],ch[i],ph[i],radii[i])
            h=jnp.concatenate((ch[i],transfer),-1)
            ch.append(self.coarse_SA[i](cx[i],cv[i],h,cx[i+1],cv[i+1],ci[i],radii[i],global_feature))
        pd=list(ph);cd=list(ch)
        for i in range(3,-1,-1):
            pd[i]=self.partial_FP[i](px[i],px[i+1],pv[i],pv[i+1],ph[i],pd[i+1])
            transfer=self.decoder_transfer[i+1](cx[i+1],px[i+1],cv[i+1],pv[i+1],cd[i+1],pd[i+1],radii[i+1])
            low=jnp.concatenate((cd[i+1],transfer),-1)
            cd[i]=self.coarse_FP[i](cx[i],cx[i+1],cv[i],cv[i+1],ch[i],low,global_feature)
        transfer=self.decoder_transfer[0](cx[0],px[0],cv[0],pv[0],cd[0],pd[0],radii[0])
        h=self.output_hidden(jnp.concatenate((coarse,cd[0],transfer),-1),cm)
        displacement=self.displacement(h);corrected,fine=adaptive_children(coarse,displacement,self.scale)
        return corrected,fine,displacement
    def sample(self,p,mask,key,coarse=None):
        if coarse is None:raise ValueError('RFNet needs frozen Stage-1 predictions, not GT')
        return self.forward(coarse,p,mask)[1]
    def loss(self,p,mask,gt,key,config,coarse=None):
        if coarse is None:raise ValueError('Missing generated Stage-1 cache')
        assert gt.shape[1:]==(16384,3)
        corrected,fine,disp=self.forward(jax.lax.stop_gradient(coarse),p,mask)
        value=chamfer(fine,gt,**config['chamfer'])
        return value,dict(dense_cd=value,center_displacement_abs=jnp.abs(disp[...,:3]*self.scale).mean(),
            child_displacement_abs=jnp.abs(disp[...,3:]*self.scale/math.sqrt(8)).mean(),
            input_coarse_std=coarse.std(),output_std=fine.std())


sample_rf=nnx.jit(lambda model,p,mask,key,coarse:model.sample(p,mask,key,coarse))
