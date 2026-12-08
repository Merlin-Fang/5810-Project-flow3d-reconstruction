"""Load the verified inference-only FM2048 + RFNet16K bundle."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict

from .data import digest
from .engine import model_factory, source_hashes, state_hash
from .integrity import verify_sources
from .models import sample
from .rfnet import sample_rf


def parameter_arrays(model):
    state = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    return {"/".join(map(str, path)): np.asarray(value)
            for path, value in flatten_dict(state).items()}


def _load_stage(directory, kind, identity):
    config_path = directory / "config.json"
    if digest(config_path) != identity["config_sha256"]:
        raise ValueError(f"{kind} config SHA-256 mismatch")
    config = json.loads(config_path.read_text())
    if config["model"] != kind or config["seed"] != identity["seed"] or config["source_hashes"] != source_hashes():
        raise ValueError(f"{kind} configuration or source mismatch")
    weights = directory / "weights.npz"
    if weights.stat().st_size != identity["weights_bytes"] or digest(weights) != identity["weights_sha256"]:
        raise ValueError(f"{kind} weights SHA-256 mismatch")

    model = model_factory(kind, config["seed"], config)
    state = nnx.state(model, nnx.Param)
    expected = flatten_dict(nnx.to_pure_dict(state))
    names = {"/".join(map(str, path)): path for path in expected}
    restored = {}
    with np.load(weights, allow_pickle=False) as archive:
        if len(archive.files) != len(names) or set(archive.files) != names.keys():
            raise ValueError(f"{kind} tensor names mismatch")
        for name, path in names.items():
            array = archive[name]
            reference = expected[path]
            if array.shape != reference.shape or array.dtype != reference.dtype or not np.isfinite(array).all():
                raise ValueError(f"Invalid {kind} tensor: {name}")
            restored[path] = jnp.asarray(array)
    nnx.replace_by_pure_dict(state, unflatten_dict(restored))
    nnx.update(model, state)
    if state_hash(model, params_only=True) != identity["parameters_sha256"]:
        raise ValueError(f"{kind} parameter state SHA-256 mismatch")
    return model


class PortableCompletionPredictor:
    """Paired sampler with the same explicit-key contract as the original predictor."""

    output_points = 16384

    def __init__(self, generator, refiner, metadata):
        self.generator = generator
        self.refiner = refiner
        self.metadata = metadata

    def __call__(self, partial, mask, key):
        partial, mask, key = map(jnp.asarray, (partial, mask, key))
        if partial.ndim != 3 or partial.shape[1:] != (2048, 3) or partial.dtype != jnp.float32:
            raise ValueError("partial must be float32[B,2048,3] in native coordinates")
        if mask.shape != partial.shape[:2] or mask.dtype != jnp.bool_:
            raise ValueError("mask must be bool[B,2048], True for real observations")
        valid = np.asarray(mask)
        if not valid.any(axis=1).all() or not np.isfinite(np.asarray(partial)[valid]).all():
            raise ValueError("Each observation must contain finite valid XYZ points")
        if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
            key = jax.random.key_data(key)
        if key.dtype != jnp.uint32 or key.shape not in ((2,), (len(partial), 2)):
            raise ValueError("key must be a JAX PRNG key or uint32[2]/[B,2] keys")
        coarse = sample(self.generator, partial, mask, key)
        return sample_rf(self.refiner, partial, mask, key, coarse)


def load_portable_completion(bundle, *, allow_cpu=False):
    """Load an extracted bundle directory without Orbax, dataset, or training cache I/O."""
    verify_sources()
    if not allow_cpu and jax.default_backend() != "gpu":
        raise RuntimeError("Configure CUDA or explicitly opt into CPU with allow_cpu=True")
    bundle = Path(bundle)
    reference = json.loads(Path(__file__).with_name("portable_identity.json").read_text())
    metadata = json.loads((bundle / "manifest.json").read_text())
    if metadata != reference:
        raise ValueError("Bundle identity differs from the verified FM/RFNet reference")
    return PortableCompletionPredictor(
        _load_stage(bundle / "fm", "fm", reference["fm"]),
        _load_stage(bundle / "rfnet", "rfnet", reference["rfnet"]),
        metadata,
    )
