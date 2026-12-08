"""Shared exact, tiled Chamfer. No sampled targets or quadratic autodiff tape.

The frozen NN assignments select the correct piecewise derivative. CUDA scatter
lowering is controlled and validated by the runner, not hidden in this loss.
"""
from functools import partial
import jax
import jax.numpy as jnp
from models.overnight_diagnostics import nearest_indices


@jax.custom_jvp
def safe_norm(x):
    return jnp.sqrt(jnp.sum(jnp.square(x),axis=-1))


@safe_norm.defjvp
def _norm_jvp(primals,tangents):
    x,=primals;dx,=tangents;n=safe_norm(x)
    # Explicit zero subgradient at coincident points; no epsilon change to values.
    derivative=jnp.sum(x*dx,axis=-1)/jnp.where(n>0,n,1.)
    return n,jnp.where(n>0,derivative,0.)


def selected_chamfer(p,q,ip,iq,kind='l1'):
    qp=jnp.take_along_axis(q,ip[...,None],axis=1)
    pq=jnp.take_along_axis(p,iq[...,None],axis=1)
    distance=(lambda x:jnp.square(x).sum(-1)) if kind=='l2' else safe_norm
    return .5*(distance(p-qp).mean()+distance(q-pq).mean())


def chamfer(p,q,kind='l1',query_tile=512,reference_tile=2048):
    if kind not in ['l1','l2']:raise ValueError(kind)
    if p.ndim!=3 or q.ndim!=3 or p.shape[0]!=q.shape[0] or p.shape[-1]!=3 or q.shape[-1]!=3:raise ValueError('Expected [B,N,3], [B,M,3]')
    ip=nearest_indices(p,q,query_tile,reference_tile)
    iq=nearest_indices(q,p,query_tile,reference_tile)
    return selected_chamfer(p,q,ip,iq,kind)


chamfer_jit=jax.jit(chamfer,static_argnames=('kind','query_tile','reference_tile'))
