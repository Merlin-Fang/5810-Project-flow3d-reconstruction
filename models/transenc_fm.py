"""Conditional flow-matching model (Encoder + Decoder) and the ODE sampler.

The `FM` class is copied verbatim from the toy-notebook model cell: its `__call__` *is*
the training forward pass and returns the flow-matching loss directly. Shared unchanged
across experiments.

`sample()` is the notebook's ODE integrator. The notebook version read `config.in_dim`
and `config.num_integration_steps` off a module-level global `config`; in library form
those two scalars are passed in explicitly instead (via the `config` argument, unpacked
before the jitted core so they stay static). The integration body is otherwise identical.
"""
import math

import jax
import jax.numpy as jnp
from jax import random
from flax import nnx

from .coupling import pair


class TimeEmbedding(nnx.Module):
    """Sinusoidal time embedding + 2-layer MLP -> [M, embedding_dim]."""
    def __init__(self, emb_dim, dim, rngs):
        assert emb_dim % 2 == 0
        self.freqs = nnx.Param(jnp.exp(-jnp.arange(0, emb_dim, step=2) / emb_dim * math.log(10000)))
        self.emb_dim = emb_dim
        self.linear1 = nnx.Linear(emb_dim, dim, rngs=rngs)
        self.linear2 = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, t):
        angles = t[:, None] * self.freqs[...][None, :]
        emb = jnp.stack([jnp.sin(angles), jnp.cos(angles)], axis=-1).reshape(t.shape[0], self.emb_dim)
        return self.linear2(nnx.silu(self.linear1(emb)))


class FiLMResBlock(nnx.Module):
    """Residual MLP block over per-point features, FiLM-modulated by the conditioning vector."""
    def __init__(self, dim, cond_dim, rngs):
        self.norm = nnx.LayerNorm(dim, rngs=rngs)
        self.lin1 = nnx.Linear(dim, dim, rngs=rngs)
        self.lin2 = nnx.Linear(dim, dim, rngs=rngs)
        self.film = nnx.Linear(cond_dim, dim * 2, rngs=rngs)

    def __call__(self, h, cond):
        scale, shift = jnp.split(self.film(cond), 2, axis=-1)
        r = self.norm(h) * (1.0 + scale) + shift
        r = self.lin2(nnx.silu(self.lin1(r)))
        return h + r


class Decoder(nnx.Module):
    """Flow-matching velocity field v(x_t, t, c) over a FLAT batch of points."""
    def __init__(self, in_dim, embedding_dim, config, rngs):
        dim = config.hidden_dim
        self.time_embedding = TimeEmbedding(embedding_dim, embedding_dim, rngs=rngs)
        self.input_proj = nnx.Linear(in_dim, dim, rngs=rngs)
        self.blocks = nnx.List([
            FiLMResBlock(dim, embedding_dim, rngs=rngs) for _ in range(config.num_layers)
        ])
        self.out_norm = nnx.LayerNorm(dim, rngs=rngs)
        self.out = nnx.Linear(dim, in_dim, rngs=rngs)

    def __call__(self, x, t, c):
        cond = self.time_embedding(t) + c
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)
        return self.out(self.out_norm(h))


class MultiHeadSelfAttention(nnx.Module):
    """Standard multi-head self-attention over a set of tokens [B, T, D]."""
    def __init__(self, dim, num_heads, rngs):
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nnx.Linear(dim, dim * 3, rngs=rngs)
        self.proj = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = jax.nn.softmax(jnp.einsum("bhtd,bhsd->bhts", q, k) * self.scale, axis=-1)
        out = jnp.einsum("bhts,bhsd->bhtd", attn, v).transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.proj(out)


class TransolverBlock(nnx.Module):
    """One physics-attention block: slice -> attention over slices -> deslice.

    `mask` (optional [B, N] bool, True at real points / False at padding -- added for
    examples/earthquake_fault_windows' ragged real instances; see that experiment's data.py
    docstring) is the ONE place padding must be excluded: the slice pool below aggregates over
    the point axis N (`num`/`den` sum over n), so a padded point would otherwise leak into every
    slice token. Zeroing its slice-assignment weight `w` removes it from both the pool AND the
    deslice (padded points then get 0 added and keep their residual h, which downstream re-masks
    anyway). With the weights masked, a real point's output is invariant to how much padding
    shares its batch -- every cross-point interaction in this block flows through `w`. Default
    None leaves `w` untouched, reproducing the original unmasked block byte-for-byte (sakura/lgcp
    never pad)."""
    def __init__(self, dim, num_slices, num_heads, rngs):
        self.slice_proj = nnx.Linear(dim, num_slices, rngs=rngs)
        self.attn = MultiHeadSelfAttention(dim, num_heads, rngs=rngs)
        self.norm1 = nnx.LayerNorm(dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(dim, rngs=rngs)
        self.ffn1 = nnx.Linear(dim, dim * 2, rngs=rngs)
        self.ffn2 = nnx.Linear(dim * 2, dim, rngs=rngs)

    def __call__(self, h, mask=None):
        w = nnx.softmax(self.slice_proj(h), axis=-1)
        if mask is not None:
            w = w * mask[..., None].astype(w.dtype)
        num = jnp.einsum("bnm,bnd->bmd", w, h)
        den = jnp.sum(w, axis=1)[:, :, None] + 1e-6
        slice_tokens = num / den
        slice_tokens = slice_tokens + self.attn(self.norm1(slice_tokens))
        slice_tokens = slice_tokens + self.ffn2(nnx.silu(self.ffn1(self.norm2(slice_tokens))))
        return h + jnp.einsum("bnm,bmd->bnd", w, slice_tokens)


class Encoder(nnx.Module):
    """Transolver slicing encoder: point cloud [B, N, in_dim] -> embedding c [B, embedding_dim].

    `mask` (added for examples/earthquake_fault_windows, whose instances are real and ragged --
    20..242 points -- rather than a uniform sakura/lgcp pool; see that experiment's data.py module
    docstring for the full rationale): optional [B, N] bool, True at real points / False at
    padding. It is threaded through every TransolverBlock (each masks its slice pool) AND the final
    mean below, so a real point's embedding is invariant to how much padding shares its batch.
    Default None reproduces the original unmasked forward byte-for-byte, so every existing caller
    (sakura_toy, lgcp_synthetic -- neither ever pads) is unaffected.

    NOTE: for earthquake_fault_windows the models actually run are the cross-attention family
    (ca_enc_fm / rff_ca / leveled_rff), not this mean-pool encoder; the mask support here is kept
    only so the shared TransolverBlock behaves consistently wherever it is reused."""
    def __init__(self, in_dim, embedding_dim, config, rngs):
        dim = config.hidden_dim
        self.input_proj = nnx.Linear(in_dim, dim, rngs=rngs)
        self.blocks = nnx.List([
            TransolverBlock(dim, config.num_slices, config.num_heads, rngs=rngs)
            for _ in range(config.num_layers)
        ])
        self.norm = nnx.LayerNorm(dim, rngs=rngs)
        self.out1 = nnx.Linear(dim, embedding_dim, rngs=rngs)
        self.out2 = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)

    def __call__(self, points, mask=None):
        h = self.input_proj(points)
        for block in self.blocks:
            h = block(h, mask=mask)
        h = self.norm(h)
        if mask is None:
            c = jnp.mean(h, axis=1)
        else:
            m = mask[..., None].astype(h.dtype)
            c = jnp.sum(h * m, axis=1) / (jnp.sum(m, axis=1) + 1e-6)
        return self.out2(nnx.silu(self.out1(c)))


class FM(nnx.Module):
    """Encoder + conditional flow-matching decoder. __call__ IS the training forward pass and
    returns the loss directly."""
    def __init__(self, config, rngs):
        self.encoder = Encoder(config.in_dim, config.embedding_dim, config.encoder, rngs=rngs)
        self.decoder = Decoder(config.in_dim, config.embedding_dim, config.decoder, rngs=rngs)
        self.rngs = rngs
        # noise->target coupling (src/models/coupling.py); default independent = unchanged behavior.
        self.coupling = config.get("coupling", "independent")
        self.ot_epsilon = config.get("ot_epsilon", 0.1)
        self.ot_iters = config.get("ot_iters", 100)

    def __call__(self, clouds, target_points, context_mask=None):
        B, P, D = target_points.shape
        c = self.encoder(clouds, mask=context_mask)
        c = jnp.repeat(c, P, axis=0)
        t = random.uniform(self.rngs.noise(), (B * P,))
        noise = random.normal(self.rngs.noise(), (B * P, D))
        # noise->target pairing per instance on [B, P, D] (batch row = instance), then flatten for
        # the flat FiLM decoder. Independent coupling returns them unchanged (bit-identical).
        x0, x1 = pair(self.coupling, noise.reshape(B, P, D), target_points,
                      jnp.arange(B), self.ot_epsilon, self.ot_iters)
        x0 = x0.reshape(B * P, D)
        x1 = x1.reshape(B * P, D)
        x_t = (1 - t)[:, None] * x0 + t[:, None] * x1
        target_v = x1 - x0
        pred = self.decoder(x_t, t, c)
        return jnp.mean((target_v - pred) ** 2)


def sample(model, config, c, rng_key, n_sample):
    """Generate n_sample points from the distribution encoded by c, by integrating the ODE
    dx/dt = v(x, t, c) from noise (t=0) to data (t=1) with Euler steps via lax.scan."""
    return _sample(model, c, rng_key, n_sample, config.in_dim, config.num_integration_steps)


@nnx.jit(static_argnames=('n_sample', 'in_dim', 'num_integration_steps'))
def _sample(model, c, rng_key, n_sample, in_dim, num_integration_steps):
    x = random.normal(rng_key, (n_sample, in_dim))
    c = jnp.broadcast_to(c, (n_sample, c.shape[0]))
    dt = 1.0 / num_integration_steps

    def scan_body(x, i):
        t = jnp.full((n_sample,), i * dt)
        return x + dt * model.decoder(x, t, c), None

    x, _ = jax.lax.scan(scan_body, x, jnp.arange(num_integration_steps))
    return x

    

def build_model(config):
    """One canonical model, parameterized entirely by `config` (no dataset-specific wiring)."""
    return FM(config, rngs=nnx.Rngs(config.seed))