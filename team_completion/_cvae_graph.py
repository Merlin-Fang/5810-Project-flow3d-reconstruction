"""Frozen inference graph, copied mathematically unchanged from the audited PCN CVAE.

Only inference-active modules are present. No posterior, training loss, optimizer,
data loader or FM imports. Export verification checks bitwise CUDA equivalence.
PCN component reference: wentaoyuan/pcn, MIT; see licenses/pcn.txt.
"""
import jax
import jax.numpy as jnp
from flax import nnx


class MLP(nnx.Module):
    def __init__(self, dims, rngs):
        self.layers = nnx.List([nnx.Linear(a, b, rngs=rngs) for a, b in zip(dims, dims[1:])])

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = nnx.relu(x)
        return x


def masked_max(x, mask):
    value = jnp.max(jnp.where(mask[..., None], x, -jnp.inf), axis=1)
    return jnp.where(jnp.any(mask, axis=1, keepdims=True), value, 0.)


class PCNEncoder(nnx.Module):
    def __init__(self, rngs):
        self.local = MLP([3, 128, 256], rngs)
        self.global_mlp = MLP([512, 512, 1024], rngs)

    def __call__(self, x, mask):
        x = jnp.where(mask[..., None], x, 0.)
        h = self.local(x)
        g = masked_max(h, mask)
        h = self.global_mlp(jnp.concatenate((h, jnp.broadcast_to(g[:, None], h.shape)), -1))
        return masked_max(h, mask)


class GaussianHead(nnx.Module):
    def __init__(self, rngs):
        self.mlp = MLP([1024, 256, 128], rngs)

    def __call__(self, x):
        mu, lv = jnp.split(self.mlp(x), 2, -1)
        return mu, jnp.clip(lv, -8., 6.)


class FrozenCVAE(nnx.Module):
    def __init__(self):
        r = nnx.Rngs(0)
        self.encoder = PCNEncoder(r)
        self.prior = GaussianHead(r)
        self.coarse_decoder = MLP([1088, 1024, 1024, 3072], r)
        self.folding_decoder = MLP([1093, 512, 512, 3], r)

    def sample(self, p, mask, key):
        c = self.encoder(p, mask)
        mu, lv = self.prior(c)
        eps = (jax.vmap(lambda k: jax.random.normal(k, mu.shape[1:]))(key)
               if key.ndim == 2 else jax.random.normal(key, mu.shape))
        z = mu + jnp.exp(.5 * lv) * eps
        context = jnp.concatenate((c, z), -1)
        coarse = self.coarse_decoder(context).reshape(-1, 1024, 3)
        a, b = jnp.meshgrid(jnp.linspace(-.05, .05, 4), jnp.linspace(-.05, .05, 4), indexing='xy')
        grid = jnp.stack((a.ravel(), b.ravel()), -1)
        center = jnp.repeat(coarse, 16, axis=1)
        features = jnp.concatenate((jnp.broadcast_to(jnp.tile(grid, (1024, 1)), (len(c), 16384, 2)), center,
                                    jnp.broadcast_to(context[:, None], (len(c), 16384, 1088))), -1)
        return center + self.folding_decoder(features)


sample = nnx.jit(lambda model, p, mask, key: model.sample(p, mask, key))
