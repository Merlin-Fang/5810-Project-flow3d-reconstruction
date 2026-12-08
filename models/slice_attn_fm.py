"""E1.2: generated-point communication through a bounded set of latent slices."""

import jax
import jax.numpy as jnp
from flax import nnx

from .set_fm import InteractingDecoder, SharedTimeFM
from .transenc_fm import TransolverBlock


class SliceInteraction(TransolverBlock):
    def diagnostics(self, h, mask=None):
        w = jax.nn.softmax(self.slice_proj(h), axis=-1)
        weights = jnp.ones(h.shape[:2], dtype=h.dtype) if mask is None else mask.astype(h.dtype)
        w = w * weights[..., None]
        mass = w.sum(axis=1)
        slices = jnp.einsum("bnm,bnd->bmd", w, h) / (mass[..., None] + 1e-6)
        attention_delta = self.attn(self.norm1(slices))
        occupancy = mass / jnp.maximum(weights.sum(axis=1, keepdims=True), 1)
        return {"assignment_entropy": -(w * jnp.log(jnp.maximum(w, 1e-12))).sum() / jnp.maximum(weights.sum(), 1),
                "occupancy_min": occupancy.min(), "occupancy_max": occupancy.max(),
                "occupancy_std": jnp.std(occupancy, axis=-1).mean(),
                "attention_delta_norm": jnp.linalg.norm(attention_delta, axis=-1).mean(),
                "deslice_delta_norm": jnp.linalg.norm(self(h, mask=mask) - h, axis=-1).mean()}


class Decoder(InteractingDecoder):
    def __init__(self, in_dim, embedding_dim, config, rngs):
        super().__init__(in_dim, embedding_dim, config, rngs)
        self.interaction = SliceInteraction(config.hidden_dim, config.get("interaction_slices", 32),
                                            config.get("num_heads", 4), rngs=rngs)


def build_model(config):
    return SharedTimeFM(config, Decoder, rngs=nnx.Rngs(config.seed))
