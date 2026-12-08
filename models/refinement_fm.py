"""Independent conditional FM from a cached stage-one cloud to its paired target."""

import jax
import jax.numpy as jnp
from flax import nnx

from .ca_enc_fm import FM


def interpolation(source, target, t):
    if source.shape != target.shape or source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("refinement requires equal [B, P, 3] source/target shapes")
    if t.shape != source.shape[:2]:
        raise ValueError("time must have shape [B, P]")
    source, target = jax.lax.stop_gradient(source), jax.lax.stop_gradient(target)
    return (1 - t)[..., None] * source + t[..., None] * target, target - source


class RefinementFM(FM):
    def __call__(self, clouds, target_points, context_mask=None, *, source_points):
        tokens = self.encoder(clouds, mask=context_mask)
        # Same per-point uniform time sampling and velocity MSE as the base FM.
        t = jax.random.uniform(self.rngs.noise(), target_points.shape[:2])
        x_t, target_v = interpolation(source_points, target_points, t)
        prediction = self.decoder(x_t, t, tokens)
        return jnp.mean((prediction - target_v) ** 2)


def build_model(config):
    # Normal initialization; no reference to the frozen model or its parameters.
    return RefinementFM(config, rngs=nnx.Rngs(config.seed))


def sample_from_source(model, config, conditioning, source):
    if source.ndim != 2 or source.shape[-1] != config.in_dim:
        raise ValueError("refinement sampling requires a [P, in_dim] source")
    if config.num_integration_steps < 1:
        raise ValueError("Euler step count must be positive")
    return _integrate(model, conditioning, jax.lax.stop_gradient(source),
                      config.num_integration_steps)


@nnx.jit(static_argnames=("steps",))
def _integrate(model, conditioning, source, steps):
    dt = 1.0 / steps

    def advance(x, index):
        # Time starts at zero independently of the stage-one integration.
        t = jnp.full(x.shape[:2], index * dt)
        return x + dt * model.decoder(x, t, conditioning[None]), None

    output, _ = jax.lax.scan(advance, source[None], jnp.arange(steps))
    return output[0]
