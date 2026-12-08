"""E3 encoders only. Vanilla FM objective/decoder/readout/sampler remain unchanged.

LinearNO core follows the official plain (non-convolutional) implementation at
HiPRL/LinearNO commit 3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269,
Standard_PDE_Benchmark/model/LinearAttnNeuralOperator.py::LinearNO.
The existing Vanilla input/readout and SiLU FFN are retained for this ablation.
"""
import jax
import jax.numpy as jnp
from flax import nnx

from .ca_enc_fm import Encoder, FM as VanillaFM, sample


def masked_point_softmax(logits, mask):
    """[B,H,N,M] softmax over valid N; empty clouds yield zero, with finite grads."""
    if mask is None:
        return jax.nn.softmax(logits, axis=-2)
    valid = mask[:, None, :, None]
    safe = jnp.where(valid, logits, jnp.finfo(logits.dtype).min)
    weights = jax.nn.softmax(safe, axis=-2) * valid.astype(logits.dtype)
    return weights / jnp.maximum(weights.sum(axis=-2, keepdims=True), 1e-12)


class NoSliceAttentionBlock(nnx.Module):
    """Delete only the attention residual branch (including its private pre-LN).

    Preserve the original shared slice/deslice weights, normalized slice FFN,
    and point-feature residual exactly. No dormant attention parameters remain.
    """
    def __init__(self, original):
        self.slice_proj = original.slice_proj
        self.norm2 = original.norm2
        self.ffn1, self.ffn2 = original.ffn1, original.ffn2

    def __call__(self, h, mask=None):
        w = nnx.softmax(self.slice_proj(h), axis=-1)
        if mask is not None:
            w = w * mask[..., None].astype(w.dtype)
        s = jnp.einsum('bnm,bnd->bmd', w, h) / (w.sum(axis=1)[..., None] + 1e-6)
        s = s + self.ffn2(nnx.silu(self.ffn1(self.norm2(s))))
        return h + jnp.einsum('bnm,bmd->bnd', w, s)


class LinearNOMixing(nnx.Module):
    """Independent Q/K projections shared across heads, as in official plain core.

    Q: softmax over M latent channels; K: softmax over valid N points.
    The latent operation is identity: Q (K^T V), without slice self-attention.
    """
    def __init__(self, dim, heads, slices, rngs):
        if dim % heads:
            raise ValueError('hidden width must divide evenly into heads')
        self.heads, self.head_dim = heads, dim // heads
        self.in_project_x = nnx.Linear(dim, dim, rngs=rngs)
        self.to_q = nnx.Linear(self.head_dim, slices, use_bias=False, rngs=rngs)
        self.to_k = nnx.Linear(self.head_dim, slices, use_bias=False, rngs=rngs)
        self.to_v = nnx.Linear(self.head_dim, self.head_dim, use_bias=False, rngs=rngs)
        self.to_out = nnx.Linear(dim, dim, rngs=rngs)

    def components(self, x, mask=None):
        b, n, d = x.shape
        x = self.in_project_x(x).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        q = jax.nn.softmax(self.to_q(x), axis=-1)
        k = masked_point_softmax(self.to_k(x), mask)
        if mask is not None:
            q = q * mask[:, None, :, None].astype(q.dtype)
        v = self.to_v(x)
        latent = jnp.einsum('bhnm,bhnd->bhmd', k, v)
        mixed = jnp.einsum('bhnm,bhmd->bhnd', q, latent)
        output = self.to_out(mixed.transpose(0, 2, 1, 3).reshape(b, n, d))
        if mask is not None:
            output = output * mask[..., None].astype(output.dtype)
        return output, q, k, latent

    def __call__(self, x, mask=None):
        return self.components(x, mask)[0]


class LinearNOBlock(nnx.Module):
    """Official pre-LN mixing + pointwise residual FFN wrapper; local SiLU FFN."""
    def __init__(self, original, config, rngs):
        self.norm1, self.norm2 = original.norm1, original.norm2
        self.ffn1, self.ffn2 = original.ffn1, original.ffn2
        self.mixing = LinearNOMixing(config.hidden_dim, config.num_heads, config.num_slices, rngs)

    def __call__(self, h, mask=None):
        h = h + self.mixing(self.norm1(h), mask)
        return h + self.ffn2(nnx.silu(self.ffn1(self.norm2(h))))


class AblationEncoder(Encoder):
    """Inherit the exact Vanilla forward/readout, replacing only its block list."""
    def __init__(self, original, config, variant, seed):
        self.input_proj, self.norm = original.input_proj, original.norm
        self.token_proj = original.token_proj
        self.out1, self.out2 = original.out1, original.out2
        if variant == 'no_slice_attention':
            blocks = [NoSliceAttentionBlock(block) for block in original.blocks]
        elif variant == 'linearno':
            rngs = nnx.Rngs(params=seed + 1000)
            blocks = [LinearNOBlock(block, config, rngs) for block in original.blocks]
        else:
            raise ValueError(f'unsupported encoder ablation: {variant}')
        self.blocks = nnx.List(blocks)


class FM(VanillaFM):
    def __init__(self, config):
        # Construct the identical original first: decoder AND noise RNG state match
        # the fresh control. New-core initialization has its own independent stream.
        super().__init__(config, rngs=nnx.Rngs(config.seed))
        self.encoder = AblationEncoder(self.encoder, config.encoder, config.encoder_variant, config.seed)


def encoder_trace(encoder, points, mask):
    """Diagnostic-only forward trace for both the real control and the new blocks."""
    h = encoder.input_proj(points)
    states = {'input_projection': h}
    weights = {}
    for i, block in enumerate(encoder.blocks):
        prefix = f'block_{i}'
        if isinstance(block, LinearNOBlock):
            mixed, q, k, latent = block.mixing.components(block.norm1(h), mask)
            weights[prefix+'_Q'], weights[prefix+'_K'] = q, k
            states[prefix+'_slice_pre'] = latent.transpose(0, 2, 1, 3).reshape(len(h), latent.shape[2], -1)
            states[prefix+'_mixing_update'] = mixed
            post_mixing = h + mixed
            states[prefix+'_after_mixing'] = post_mixing
        else:
            w = nnx.softmax(block.slice_proj(h), axis=-1) * mask[..., None]
            s = jnp.einsum('bnm,bnd->bmd', w, h) / (w.sum(1)[..., None] + 1e-6)
            weights[prefix+'_Q'] = w[:, None]
            weights[prefix+'_K'] = (w / (w.sum(1, keepdims=True) + 1e-6))[:, None]
            states[prefix+'_slice_pre'] = s
            if not isinstance(block, NoSliceAttentionBlock):
                s = s + block.attn(block.norm1(s))
            states[prefix+'_slice_after_attention'] = s
            s = s + block.ffn2(nnx.silu(block.ffn1(block.norm2(s))))
            states[prefix+'_slice_after_ffn'] = s
            states[prefix+'_mixing_update'] = jnp.einsum('bnm,bmd->bnd', w, s)
        h = block(h, mask=mask)
        states[prefix+'_output'] = h
    states['pre_final_norm'] = h
    h = encoder.norm(h)
    states['post_final_norm'] = h
    w = nnx.softmax(encoder.token_proj(h), axis=-1) * mask[..., None]
    pooled = jnp.einsum('bnt,bnd->btd', w, h)/(w.sum(1)[..., None]+1e-6)
    states['pooled_pre_mlp'] = pooled
    states['output_tokens'] = encoder.out2(nnx.silu(encoder.out1(pooled)))
    weights['final_pool'] = (w / (w.sum(1, keepdims=True)+1e-6))[:, None]
    return states, weights


def build_model(config):
    if config.coupling != 'independent' or config.get('body_penalty_coeff', 0):
        raise ValueError('E3 fixes the unregularized independent Vanilla objective')
    return FM(config)
