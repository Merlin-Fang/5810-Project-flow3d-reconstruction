"""Shared E1 training path and decoder insertion point; vanilla FM is unchanged."""

import jax
import jax.numpy as jnp
from flax import nnx

from .ca_enc_fm import Decoder, Encoder
from .coupling import pair_independent


class InteractingDecoder(Decoder):
    """One generated-set interaction before the existing four conditional blocks."""

    def point_features(self, x, t):
        b, n, _ = x.shape
        return self.input_proj(x) + self.time_embedding(t.reshape(-1)).reshape(b, n, -1)

    def __call__(self, x, t, tokens, *, generated_mask=None, interaction_enabled=True):
        h = self.point_features(x, t)
        if interaction_enabled:
            h = self.interaction(h, mask=generated_mask)
        for block in self.blocks:
            h = block(h, tokens)
        return self.out(self.out_norm(h))


class SharedTimeFM(nnx.Module):
    def __init__(self, config, decoder_type, *, rngs):
        if config.coupling != "independent" or config.in_dim != 3:
            raise ValueError("E1 requires independent coupling in three dimensions")
        self.encoder = Encoder(config.in_dim, config.embedding_dim, config.encoder, rngs=rngs)
        self.decoder = decoder_type(config.in_dim, config.embedding_dim, config.decoder, rngs=rngs)
        self.rngs = rngs

    def training_path(self, targets):
        b, n, _ = targets.shape
        # Fresh per-cloud times, shared across points; independent clouds stay separate.
        cloud_t = jax.random.uniform(self.rngs.noise(), (b, 1))
        t = jnp.broadcast_to(cloud_t, (b, n))
        noise = jax.random.normal(self.rngs.noise(), targets.shape)
        source, target = pair_independent(noise, targets, jnp.arange(b))
        x = (1 - t)[..., None] * source + t[..., None] * target
        return source, target, t, x, target - source

    def __call__(self, clouds, target_points, context_mask=None):
        tokens = self.encoder(clouds, mask=context_mask)
        _, _, t, x, velocity = self.training_path(target_points)
        return jnp.mean((self.decoder(x, t, tokens) - velocity) ** 2)
