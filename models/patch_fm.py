"""One E2 PatchFM; the standard/anchor source transformation is its sole A/B switch."""

import jax
import jax.numpy as jnp
from flax import nnx

from .ca_enc_fm import CrossAttnResBlock
from .transenc_fm import TimeEmbedding, TransolverBlock
from .patch_anchor import load_geometry


class PatchFeatureProjection(nnx.Module):
    """FM-supervised regional features from predicted coordinates and encoder tokens."""
    def __init__(self, config, rngs):
        dim = config.decoder.hidden_dim
        self.anchor_projection = nnx.Linear(3, dim, rngs=rngs)
        self.cross = CrossAttnResBlock(dim, config.embedding_dim, 4, rngs)
        self.norm = nnx.LayerNorm(dim, rngs=rngs)
        self.out = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, tokens, anchors):
        # These queries read observation tokens only, never generated patch states.
        h = self.anchor_projection(anchors)
        return self.out(self.norm(self.cross(h, tokens)))


class LocalDecoder(nnx.Module):
    def __init__(self, config):
        dim = config.decoder.hidden_dim
        rngs = nnx.Rngs(params=config.seed)
        self.patch_features = PatchFeatureProjection(config, rngs)
        self.input_proj = nnx.Linear(3, dim, rngs=rngs)
        self.time_embedding = TimeEmbedding(config.embedding_dim, dim, rngs)
        self.patch_projection = nnx.Linear(dim + 3, dim, rngs=rngs)
        self.local = TransolverBlock(dim, config.patch.local_slices, 4, rngs)
        self.blocks = nnx.List([CrossAttnResBlock(dim, config.embedding_dim, 4, rngs)
                                for _ in range(config.decoder.num_layers)])
        self.out_norm = nnx.LayerNorm(dim, rngs=rngs)
        self.out = nnx.Linear(dim, 3, rngs=rngs)

    def __call__(self, x, t, tokens, anchors, features):
        # Each row is ONE patch. All point reductions and attention stay in that row.
        b, n, _ = x.shape
        h = self.input_proj(x) + self.time_embedding(t.reshape(-1)).reshape(b, n, -1)
        h = h + self.patch_projection(jnp.concatenate((anchors, features), axis=-1))[:, None]
        h = self.local(h)
        for block in self.blocks:
            h = block(h, tokens)
        return self.out(self.out_norm(h))


class PatchFM(nnx.Module):
    def __init__(self, config, *, geometry=None):
        if config.source_distribution not in {'standard', 'anchor'}:
            raise ValueError('unsupported E2 source distribution')
        self.geometry = load_geometry(config) if geometry is None else geometry
        self.decoder = LocalDecoder(config)
        self.source_distribution = config.source_distribution
        self.sigma = float(config.source_sigma)
        self.rngs = nnx.Rngs(noise=config.noise_seed, time=config.time_seed)

    def source(self, epsilon, anchors):
        if self.source_distribution == 'standard':
            return epsilon
        return anchors[..., None, :] + self.sigma * epsilon

    def training_path(self, target, anchors):
        b, k, m, _ = target.shape
        epsilon = jax.random.normal(self.rngs.noise(), target.shape)
        times = jax.random.uniform(self.rngs.time(), (b, k))
        t = jnp.broadcast_to(times[..., None], (b, k, m))
        x0 = self.source(epsilon, anchors)
        return epsilon, t, (1-t[..., None])*x0 + t[..., None]*target, target-x0, x0

    def __call__(self, observations, targets, context_mask=None, *, patch_queries):
        tokens, anchors, _ = self.geometry(observations, mask=context_mask)
        rows = jnp.arange(len(observations))[:, None]
        anchors = anchors[rows, patch_queries]
        features = self.decoder.patch_features(tokens, anchors)
        _, t, x, velocity, _ = self.training_path(targets, anchors)
        b, k, m, _ = x.shape
        conditioning = jnp.broadcast_to(tokens[:, None], (b, k, *tokens.shape[1:])).reshape(b*k, *tokens.shape[1:])
        predicted = self.decoder(x.reshape(b*k,m,3), t.reshape(b*k,m), conditioning,
                                 anchors.reshape(b*k,3), features.reshape(b*k,-1)).reshape(b,k,m,3)
        return jnp.mean((predicted-velocity)**2)


@nnx.jit
def condition(model, observations, mask):
    tokens, anchors, _ = model.geometry(observations, mask=mask)
    return tokens, anchors, model.decoder.patch_features(tokens, anchors)


@nnx.jit(static_argnames=('steps',))
def sample(model, conditioning, key, *, steps=50):
    tokens, anchors, features = conditioning
    epsilon = jax.random.normal(key, (len(anchors),256,3))
    x0 = model.source(epsilon, anchors)
    tokens = jnp.broadcast_to(tokens[None], (len(anchors),*tokens.shape))
    def advance(x, index):
        t = jnp.full(x.shape[:2], index/steps)
        return x + model.decoder(x,t,tokens,anchors,features)/steps, None
    points, _ = jax.lax.scan(advance, x0, jnp.arange(steps))
    return points.reshape(16384,3)


def build_model(config):
    return PatchFM(config)
