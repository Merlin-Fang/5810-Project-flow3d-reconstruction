"""E1.1: learned mean-pooled generated-set feedback, without point attention."""

import jax.numpy as jnp
from flax import nnx

from .set_fm import InteractingDecoder, SharedTimeFM


class SetPool(nnx.Module):
    def __init__(self, dim, pool_dim, *, rngs):
        self.norm = nnx.LayerNorm(dim, rngs=rngs)
        self.phi1 = nnx.Linear(dim, pool_dim, rngs=rngs)
        self.phi2 = nnx.Linear(pool_dim, pool_dim, rngs=rngs)
        self.fusion = nnx.Linear(pool_dim, dim, rngs=rngs)

    def summarize(self, h, mask=None):
        features = self.phi2(nnx.silu(self.phi1(self.norm(h))))
        weights = jnp.ones(h.shape[:2], dtype=h.dtype) if mask is None else mask.astype(h.dtype)
        pooled = jnp.sum(features * weights[..., None], axis=1) / jnp.maximum(weights.sum(axis=1, keepdims=True), 1)
        return features, pooled

    def __call__(self, h, mask=None):
        _, pooled = self.summarize(h, mask)
        feedback = self.fusion(pooled)[:, None, :]
        if mask is not None:
            feedback = feedback * mask[..., None]
        return h + feedback

    def diagnostics(self, h, mask=None):
        features, pooled = self.summarize(h, mask)
        return {"pooled_norm": jnp.linalg.norm(pooled, axis=-1).mean(),
                "pooled_batch_std": jnp.std(pooled, axis=0).mean(),
                "point_feature_std": jnp.std(features, axis=1).mean(),
                "feedback_norm": jnp.linalg.norm(self.fusion(pooled), axis=-1).mean()}


class Decoder(InteractingDecoder):
    def __init__(self, in_dim, embedding_dim, config, rngs):
        super().__init__(in_dim, embedding_dim, config, rngs)
        self.interaction = SetPool(config.hidden_dim, config.get("pool_dim", config.hidden_dim), rngs=rngs)


def build_model(config):
    return SharedTimeFM(config, Decoder, rngs=nnx.Rngs(config.seed))
