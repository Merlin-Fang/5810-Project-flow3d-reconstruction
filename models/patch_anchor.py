"""Common E2 observation encoder and 64-query geometric prediction head."""

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from .ca_enc_fm import Encoder, CrossAttnResBlock
from .transenc_fm import MultiHeadSelfAttention


class AnchorHead(nnx.Module):
    def __init__(self, dim=128, anchors=64, *, rngs):
        self.queries = nnx.Param(jax.random.normal(rngs.params(), (anchors, dim)) * .1)
        self.cross = nnx.List([CrossAttnResBlock(dim, dim, 4, rngs) for _ in range(3)])
        self.norm = nnx.LayerNorm(dim, rngs=rngs)
        self.self_attention = MultiHeadSelfAttention(dim, 4, rngs)
        self.out_norm = nnx.LayerNorm(dim, rngs=rngs)
        self.coordinates = nnx.Linear(dim, 3, rngs=rngs,
                                       kernel_init=jax.nn.initializers.normal(.01))

    def __call__(self, tokens):
        h = jnp.broadcast_to(self.queries[...][None], (len(tokens), *self.queries.shape))
        for block in self.cross:
            h = block(h, tokens)
        h = h + self.self_attention(self.norm(h))
        features = self.out_norm(h)
        return self.coordinates(features), features


class Geometry(nnx.Module):
    def __init__(self, config):
        rngs = nnx.Rngs(params=config.seed)
        self.encoder = Encoder(3, config.embedding_dim, config.encoder, rngs)
        self.head = AnchorHead(config.embedding_dim, config.patch.n_anchors, rngs=rngs)

    def __call__(self, observations, mask=None):
        tokens = self.encoder(observations, mask=mask)
        anchors, features = self.head(tokens)
        return tokens, anchors, features


class FrozenGeometryParameter(nnx.Variable):
    pass


def freeze_geometry(model):
    model.eval()
    for path, value in list(nnx.iter_graph(model)):
        if isinstance(value, nnx.Param):
            parent = model
            for key in path[:-1]:
                parent = parent[key] if isinstance(key, int) else getattr(parent, key)
            frozen = FrozenGeometryParameter(jax.lax.stop_gradient(value[...]))
            if isinstance(path[-1], int):
                parent[path[-1]] = frozen
            else:
                setattr(parent, path[-1], frozen)
    if jax.tree.leaves(nnx.state(model, nnx.Param)):
        raise RuntimeError('geometry still has trainable parameters')
    return model


def checkpoint_hash(path):
    digest = hashlib.sha256()
    path = Path(path)
    for p in sorted(path.rglob('*')):
        if p.is_file():
            digest.update(str(p.relative_to(path)).encode())
            digest.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return digest.hexdigest()


def resolve_geometry(config):
    if not config.get('geometry_checkpoint'):
        selected = json.loads(Path(config.geometry_manifest).read_text())
        if selected.get('gate_status') != 'GEOMETRY_GATE_PASS':
            raise ValueError('common geometry quality gate has not passed')
        config.geometry_checkpoint = selected['checkpoint_path']
        config.geometry_checkpoint_sha256 = selected['checkpoint_sha256']
        config.patch.cache_path = selected['patch_cache_path']
        config.patch.candidates = selected['patch_candidates']
        config.source_sigma = selected['source_sigma']
        config.assignment_cache = selected['assignment_cache']
    return config


def load_geometry(config):
    from src.flow3d.training.checkpoints import restore_model_parameters
    resolve_geometry(config)
    path = Path(config.geometry_checkpoint)
    if not (path / '_CHECKPOINT_METADATA').is_file():
        raise ValueError('geometry checkpoint is incomplete')
    if checkpoint_hash(path) != config.geometry_checkpoint_sha256:
        raise ValueError('geometry checkpoint identity changed')
    geometry = Geometry(config)
    restore_model_parameters(geometry, path)
    return freeze_geometry(geometry)
