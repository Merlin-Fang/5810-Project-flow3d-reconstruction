import os

import jax.numpy as jnp
import numpy as np
from flax import nnx


def chamfer_distance(gen, real):
    """Two-directional Chamfer Distance between two point sets (each [n, 2])."""
    d2 = jnp.sum((gen[:, None, :] - real[None, :, :]) ** 2, axis=-1)
    term_gen_to_real = jnp.mean(jnp.min(d2, axis=1))
    term_real_to_gen = jnp.mean(jnp.min(d2, axis=0))
    return term_gen_to_real + term_real_to_gen


def field_kl(field_a, field_b, eps=1e-8):
    """KL divergence between two non-negative gridded fields, each first normalized into a
    probability distribution over grid cells. This is the single home of the normalize+KL math:
    intensity_field_kl calls it after histogramming a point cloud, and grid-native baselines
    (e.g. src/baselines/kde, whose density is analytic on the grid) call it directly -- no
    histogramming, so the sampling-sparsity KL floor noted on intensity_field_kl does not
    apply here.

    field_a, field_b: [grid_size, grid_size] non-negative arrays on the same grid; raw
        (unnormalized) values are fine -- both are normalized internally
    Returns: scalar KL(a || b)
    """
    p = field_a / (jnp.sum(field_a) + eps)
    q = field_b / (jnp.sum(field_b) + eps)
    p = p + eps
    q = q + eps
    return jnp.sum(p * (jnp.log(p) - jnp.log(q)))


def intensity_field_kl(gen, true_field, domain_bounds=(-1.5, 1.5), eps=1e-8):
    """KL divergence between generated points' empirical density (binned onto the same grid as
    true_field) and the ground-truth normalized intensity field. Lower is better; 0 = perfect
    match in the infinite-sample limit -- with n points comparable to (or below) the number of
    grid cells, histogram sparseness puts the floor well above 0, so compare against a reference
    draw from the true field rather than against 0. Assumes true_field is already non-negative
    (e.g. exp(mu + gp_sample)) -- do not pass a raw signed GP sample.

    gen: [n, 2] generated points as (x, y); points outside the domain clip into the edge bins
    true_field: [grid_size, grid_size] non-negative field, indexed [row=y, col=x] with both axes
        ascending over the square domain (the origin="lower" convention of lgcp_synthetic's
        data.grid_coordinates)
    Returns: scalar KL(empirical || true)
    """
    grid_size = true_field.shape[0]
    lo, hi = domain_bounds
    bin_idx = jnp.clip(
        ((gen - lo) / (hi - lo) * grid_size).astype(jnp.int32), 0, grid_size - 1
    )
    flat_idx = bin_idx[:, 1] * grid_size + bin_idx[:, 0]   # row = y = gen[:, 1] -- see docstring
    empirical = jnp.zeros(grid_size * grid_size).at[flat_idx].add(1.0)
    empirical = empirical.reshape(grid_size, grid_size)
    return field_kl(empirical, true_field, eps)


def pad_ragged(arrays, width=None, dim=None, dtype=np.float32):
    """Pad a list of variable-length point sets into one dense batch plus a boolean mask.

    The single home of the ragged padding convention shared by the experiments that condition on
    real, unequal-length clouds (examples/GBIF_desert's per-species split, examples/AirfRANS_mesh's
    airfoil boundaries): real points go first, padding is zeros, and the mask is True exactly at
    the real points. Everything downstream -- the TransolverBlock slice pools, the cross-attention
    encoder's final pool, and FM's masked loss reduction -- reads that convention.

    `width` is the padded length. Pass a CATALOG-level width (the max over the whole dataset at
    this draw setting) rather than the batch max: the padded shape then depends only on the draw
    setting, so XLA compiles one shape instead of recompiling on nearly every batch. Defaults to
    this batch's own max, which is correct but recompiles.

    arrays: list of [n_i, D] arrays (n_i may be 0); all must share D
    width:  padded length W >= max(n_i); default max(n_i)
    dim:    D, required only when `arrays` is empty
    Returns (padded [B, W, D] dtype, mask [B, W] bool)
    """
    arrays = [np.asarray(a) for a in arrays]
    if not arrays:
        if dim is None:
            raise ValueError("pad_ragged: `dim` is required when `arrays` is empty")
        return (np.zeros((0, width or 0, dim), dtype=dtype),
                np.zeros((0, width or 0), dtype=bool))
    D = arrays[0].shape[1] if dim is None else dim
    counts = [len(a) for a in arrays]
    W = max(counts) if width is None else int(width)
    if W < max(counts):
        raise ValueError(f"pad_ragged: width={W} truncates a {max(counts)}-point set")
    padded = np.zeros((len(arrays), W, D), dtype=dtype)
    mask = np.zeros((len(arrays), W), dtype=bool)
    for i, (a, n) in enumerate(zip(arrays, counts)):
        padded[i, :n] = a
        mask[i, :n] = True
    return padded, mask


# ---- orbax CheckpointManager helpers (used by the MLOps run machinery) -----------------------
def build_checkpoint_managers(run_dir, rolling_max_to_keep, permanent_max_to_keep, create=True):
    """Return ``(rolling_manager, permanent_manager)`` rooted under ``run_dir/checkpoints/``.

    Mirrors the reference notebook's two-manager scheme: a `rolling` manager keeping only the
    latest few step checkpoints, and a `permanent` manager keeping a sparse long-term history.
    Orbax requires absolute directories, so `run_dir` is resolved to an absolute path here."""
    import orbax.checkpoint as ocp

    run_dir = os.path.abspath(run_dir)
    rolling_dir = os.path.join(run_dir, "checkpoints", "rolling")
    permanent_dir = os.path.join(run_dir, "checkpoints", "permanent")
    rolling = ocp.CheckpointManager(
        rolling_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=rolling_max_to_keep, create=create),
    )
    permanent = ocp.CheckpointManager(
        permanent_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=permanent_max_to_keep, create=create),
    )
    return rolling, permanent


def latest_manager(managers):
    """Pick the manager holding the LATEST step across `managers`, as ``(step, manager)``.

    Selection is strictly by max step number -- NOT "rolling first" -- so a stale permanent can
    never silently win and a permanent newer than the rolling window can never silently lose
    (same correctness requirement as the reference notebook's restore). Returns ``(None, None)``
    when none of the managers has any checkpoint yet."""
    candidates = [(m.latest_step(), m) for m in managers if m.latest_step() is not None]
    if not candidates:
        return None, None
    return max(candidates, key=lambda sm: sm[0])


def load_model(model, run_dir):
    """Restore `model`'s learnable parameters in place from the latest checkpoint (rolling or
    permanent, whichever holds the higher step) under `run_dir/checkpoints/`, and return it.

    Only ever restores the "model" item, via orbax's `partial_restore=True` -- never the
    optimizer or step also saved alongside it in the same checkpoint. This is a read-only load
    for inference/viz, so unlike a real resume (train.py, which needs the optimizer state to
    actually continue training) there's no need to reconstruct the training run's LR schedule
    just to satisfy orbax's pytree-shape check: `max_to_keep` is likewise irrelevant here (it
    only governs pruning on `.save()`, never called on this path). Build `model` with
    `build_model(config)` first; it only needs to have the right shape."""
    import orbax.checkpoint as ocp

    rolling_manager, permanent_manager = build_checkpoint_managers(
        run_dir, rolling_max_to_keep=None, permanent_max_to_keep=None, create=False)
    step, manager = latest_manager([rolling_manager, permanent_manager])
    if manager is None:
        raise FileNotFoundError(f"no checkpoint under {run_dir}/checkpoints to load")

    restored = manager.restore(step, args=ocp.args.PyTreeRestore(
        item={"model": nnx.state(model, nnx.Param)}, partial_restore=True))
    nnx.update(model, restored["model"])
    print(f"restored checkpoint at step {step} from {run_dir}")
    return model