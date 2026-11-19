"""Prior-only parameter loading and small convenience wrappers for the frozen CVAE."""
import hashlib
import json
from pathlib import Path
import numpy as np


def object_key(inference_seed, object_id, view=0):
    """The audited CVAE per-object key; call [None] for a single-object key batch."""
    import jax
    from .artifacts import validate_object
    validate_object(object_id, view)
    value = int.from_bytes(hashlib.sha256(f'{object_id}|view{view}'.encode()).digest()[:4], 'little')
    return jax.random.fold_in(jax.random.PRNGKey(inference_seed), value)


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def parameter_arrays(tree, prefix=()):
    for name, value in tree.items():
        path = prefix + (str(name),)
        if isinstance(value, dict):
            yield from parameter_arrays(value, path)
        else:
            yield '/'.join(path), value


class CVAEPredictor:
    """predictor(partial, mask, key) -> float32[B,16384,3]."""
    def __init__(self, model, metadata):
        self._model = model
        self.metadata = metadata

    def __call__(self, partial, mask, key):
        import jax
        import jax.numpy as jnp
        from ._cvae_graph import sample
        p, m = jnp.asarray(partial), jnp.asarray(mask)
        if p.ndim != 3 or p.shape[1:] != (2048, 3) or p.dtype != jnp.float32:
            raise ValueError('partial must be float32[B,2048,3] in native coordinates')
        if m.shape != p.shape[:2] or m.dtype != jnp.bool_:
            raise ValueError('mask must be bool[B,2048], True for real observations')
        if not np.all(np.asarray(m).any(axis=1)) or not np.isfinite(np.asarray(p)[np.asarray(m)]).all():
            raise ValueError('Each observation must contain finite valid XYZ points')
        if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
            key = jax.random.key_data(key)
        key = jnp.asarray(key)
        if key.dtype != jnp.uint32 or key.shape not in [(2,), (len(p), 2)]:
            raise ValueError('key must be a JAX PRNG key or uint32[2]/[B,2] keys')
        result = sample(self._model, p, m, key)
        assert result.shape == (len(p), 16384, 3) and result.dtype == jnp.float32
        return result

    def complete(self, partial_xyz, partial_mask=None, *, seed):
        """Single-object NumPy wrapper, N<=2048; only zero-padding is added."""
        import jax
        p = np.asarray(partial_xyz)
        if p.ndim != 2 or p.shape[1] != 3 or not 1 <= len(p) <= 2048 or p.dtype != np.float32:
            raise ValueError('partial_xyz must be float32[N,3], 1<=N<=2048')
        m = np.ones(len(p), bool) if partial_mask is None else np.asarray(partial_mask)
        if m.shape != (len(p),) or m.dtype != np.bool_:
            raise ValueError('partial_mask must be bool[N]')
        padded = np.zeros((1, 2048, 3), np.float32)
        mask = np.zeros((1, 2048), bool)
        padded[0, :len(p)] = p
        mask[0, :len(p)] = m
        return np.asarray(self(padded, mask, jax.random.PRNGKey(seed)))[0]


def load_cvae_predictor(*, checkpoint_path, allow_cpu=False):
    """Load a published inference bundle directory or its manifest.json file.

    No dataset, training run, posterior, optimizer, or serialized training RNG is
    loaded. CPU inference requires explicit allow_cpu=True; verified CUDA replay
    uses the documented software versions and compiler flags.
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from ._cvae_graph import FrozenCVAE
    if not allow_cpu and jax.default_backend() != 'gpu':
        raise RuntimeError('CVAE requires GPU by default; configure CUDA or explicitly allow_cpu=True')
    path = Path(checkpoint_path).expanduser().resolve()
    manifest_path = path if path.is_file() else path / 'manifest.json'
    meta = json.loads(manifest_path.read_text())
    if meta.get('format') != 'pcn_cvae16k_inference_v1' or meta.get('inference_parameters') != 7254659:
        raise ValueError('Unsupported CVAE checkpoint/configuration')
    architecture = dict(input_points=2048, encoder_feature=1024, latent=64, coarse_points=1024,
                        folding_grid=[4, 4], folding_grid_bounds=[-.05, .05], output_points=16384,
                        log_variance_bounds=[-8, 6])
    if meta.get('architecture') != architecture or _digest(Path(__file__).with_name('_cvae_graph.py')) != meta['frozen_inference_graph_sha256']:
        raise ValueError('CVAE architecture or frozen inference graph mismatch')
    weights = manifest_path.parent / 'weights.npz'
    if _digest(weights) != meta['weights_sha256']:
        raise ValueError('CVAE weights SHA256 mismatch; recopy the verified bundle')
    model = FrozenCVAE()
    state = nnx.state(model, nnx.Param)
    pure = nnx.to_pure_dict(state)
    expected = dict(parameter_arrays(pure))
    with np.load(weights, allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            raise ValueError('CVAE tensor names do not match the frozen inference graph')
        arrays = {}
        for name, ref in expected.items():
            a = archive[name]
            if a.shape != ref.shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError('Invalid CVAE tensor: ' + name)
            arrays[name] = jnp.asarray(a)
    def replace(tree, prefix=()):
        return {k: replace(v, prefix + (str(k),)) if isinstance(v, dict)
                else arrays['/'.join(prefix + (str(k),))] for k, v in tree.items()}
    nnx.replace_by_pure_dict(state, replace(pure))
    nnx.update(model, state)
    return CVAEPredictor(model, meta)
