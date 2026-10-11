"""Sakura-icon dataset: the ONLY genuinely dataset-specific logic in this experiment.

Each icon's black region is turned into a fixed pool of points sampled once, up front (pixel +
sub-pixel jitter -- see `build_pool`), normalized into a shared world coordinate system. A training
*instance* then reuses that pool: pick an icon identity, draw a random rotation/scale/translation,
and take two **disjoint** index slices of the pool as context and target -- disjointness is exact
(index-level), not just statistical, which is the same "context and target must be structurally
separate" requirement as the rectangle toy, just enforced differently since there's no closed-form
rejection sampler here.

Public interface consumed identically by the shared training loop across every experiment:
    dataset.make_training_batch(key, config, n_points, split) -> (context, target, params)
    dataset.make_batch(key, config, n_context, n_target, split) -> (context, target, params)
    dataset.point_sizes: list[int]

Here `split` is the array of eligible icon ids (dataset.train_icon_ids or dataset.test_icon_ids).
Call `SakuraDataset.build(config)` once to load the icons and precompute the pools; everything
downstream (training loop, eval, viz notebook) holds a reference to the returned instance.
"""

import dataclasses
import os

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

def point_sizes_from_config(config):
    """Discrete set of point-cloud sizes used for size-bucket sampling across batches.

    Drawn from a small set (not uniformly over [min, max]) so the jitted train step only
    recompiles a handful of times instead of every step."""
    return np.linspace(config.min_points, config.max_points, config.n_size_buckets).astype(int).tolist()


def grid_coordinates(grid_size, domain_bounds):
    """Cell-center world coordinates of the grid_size x grid_size grid over the square domain.
    Returns [grid_size^2, 2]; row-major so index i corresponds to field.reshape(-1)[i] with the
    field stored as [iy, ix] (y = rows, x = cols, both ascending -- imshow(origin="lower")).
    Identical convention to lgcp_synthetic's data.grid_coordinates (duplicated rather than
    cross-imported: each experiment's data.py is self-contained, see module docstring)."""
    lo, hi = domain_bounds
    centers = lo + (np.arange(grid_size) + 0.5) * (hi - lo) / grid_size
    xx, yy = np.meshgrid(centers, centers, indexing="xy")
    return np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)


def rasterize_mask(mask, base_scale, grid_size, domain_bounds, angle, scale, center):
    """Rasterize an icon's ink mask into a [grid_size, grid_size] binary occupancy field over
    WORLD coordinates, after applying this instance's actual (angle, scale, center) transform --
    the KDE-comparison ground truth analogous to lgcp_synthetic's analytic intensity_fields
    (occupancy rather than a smooth density, since a sakura instance has no underlying intensity
    function: a pixel is either ink or not).

    For each grid cell center (from grid_coordinates, so axis order/convention matches exactly),
    invert apply_transform to land back in the icon's own canonical pixel-mask frame, then look
    up that pixel. Cells whose inverse-mapped pixel falls outside the mask array are background
    (0) -- NOT clipped to the nearest edge pixel, since the mask's extent IS the icon's canvas
    boundary, not an arbitrary crop.

    mask: [h, w] bool ink mask (as loaded by load_icon)
    base_scale: world units per original pixel for this icon (load_icon's third return value)
    angle, scale, center: this instance's transform, in the SAME convention as apply_transform
    Returns: [grid_size, grid_size] float32 occupancy, indexed [iy, ix] (see grid_coordinates)
    """
    pts = grid_coordinates(grid_size, domain_bounds)          # [grid_size^2, 2], world (x, y)
    rel = (pts - np.asarray(center)) / scale
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    x0 = rel[:, 0] * cos_a + rel[:, 1] * sin_a                 # inverse rotation (apply_transform^-1)
    y0 = -rel[:, 0] * sin_a + rel[:, 1] * cos_a

    h, w = mask.shape
    cols = np.round(x0 / base_scale + w / 2.0).astype(int)     # inverse of pixel_to_world
    rows = np.round(h / 2.0 - y0 / base_scale).astype(int)
    in_bounds = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)

    occ = np.zeros(grid_size * grid_size, dtype=np.float32)
    occ[in_bounds] = mask[rows[in_bounds], cols[in_bounds]].astype(np.float32)
    return occ.reshape(grid_size, grid_size)


# ---- icon loading / pool building (plain functions, reused by the viz notebook too) ---------
def load_icon(path, canvas_half_extent, threshold):
    """Load one icon, threshold to a binary ink mask, and compute the scale that maps its pixel
    grid into world coordinates roughly spanning [-canvas_half_extent, canvas_half_extent]."""
    img = Image.open(path).convert("L")
    arr = np.array(img)
    mask = arr < threshold
    h, w = mask.shape
    base_scale = canvas_half_extent / (max(h, w) / 2.0)
    return img, mask, base_scale


def pixel_to_world(rows, cols, shape, scale):
    """Pixel (row, col) -> world (x, y), centered at 0 with y flipped to standard math orientation."""
    h, w = shape
    x = (cols - w / 2.0) * scale
    y = (h / 2.0 - rows) * scale
    return x, y


def build_pool(mask, scale, n_pool, rng):
    """Sample `n_pool` points ~uniformly over the ink region: pick random ink pixels (with
    replacement) and add uniform sub-pixel jitter, so the result is continuous rather than
    snapped to a pixel grid. Equivalent to rejection sampling but doesn't waste draws on background."""
    rows, cols = np.nonzero(mask)
    idx = rng.integers(0, len(rows), size=n_pool)
    jitter = rng.uniform(-0.5, 0.5, size=(n_pool, 2))
    r = rows[idx] + jitter[:, 0]
    c = cols[idx] + jitter[:, 1]
    x, y = pixel_to_world(r, c, mask.shape, scale)
    return np.stack([x, y], axis=1)


# ---- per-instance transforms (plain functions: pure, jax-native, safe to vmap/jit) -----------
def sample_instance_transform(key, config):
    """Draw a random rigid transform (angle, scale, center) -- the sakura analogue of
    `sample_rectangle_params`."""
    ka, ks, kc = jax.random.split(key, 3)
    angle = jax.random.uniform(ka, (), minval=config.angle_range[0], maxval=config.angle_range[1])
    scale = jax.random.uniform(ks, (), minval=config.scale_range[0], maxval=config.scale_range[1])
    center = jax.random.uniform(kc, (2,), minval=config.center_range[0], maxval=config.center_range[1])
    return angle, scale, center


def apply_transform(points, angle, scale, center):
    cos_a, sin_a = jnp.cos(angle), jnp.sin(angle)
    rot = jnp.array([[cos_a, -sin_a],
                     [sin_a,  cos_a]])
    return (points * scale) @ rot.T + center


def _sample_one_instance(key, pools, icon_ids, config, n_context, n_target):
    """One instance: a random icon identity from `icon_ids`, a random rigid transform, and
    n_context + n_target DISJOINT points from that icon's precomputed pool. Returns
    (context [n_context, 2], target [n_target, 2], params [5] = icon_id, angle, scale, cx, cy).
    Private module function -- called from SakuraDataset.make_batch, which owns `pools`."""
    k_idx, k_perm, k_tf = jax.random.split(key, 3)
    icon_id = icon_ids[jax.random.randint(k_idx, (), 0, icon_ids.shape[0])]
    pool = pools[icon_id]
    perm = jax.random.permutation(k_perm, pool.shape[0])
    ctx_idx = jax.lax.dynamic_slice_in_dim(perm, 0, n_context)
    tgt_idx = jax.lax.dynamic_slice_in_dim(perm, n_context, n_target)
    angle, scale, center = sample_instance_transform(k_tf, config)
    context = apply_transform(pool[ctx_idx], angle, scale, center)
    target = apply_transform(pool[tgt_idx], angle, scale, center)
    params = jnp.array([icon_id.astype(jnp.float32), angle, scale, center[0], center[1]])
    return context, target, params


# ---- the dataset object ----------------------------------------------------------------------
@dataclasses.dataclass(eq=False)
class SakuraDataset:
    """Holds the precomputed per-icon point pools plus everything derived from `config` at build
    time. `eq=False` is deliberate: the default dataclass __eq__ would compare `pools` (a jax
    array) with `==`, which returns an elementwise array rather than a bool and breaks any code
    that ever compares or hashes a dataset instance. Two dataset instances are never meant to be
    compared, so identity/no-eq is the correct semantics here.

    This is a plain Python object, not an nnx.Module and not a registered pytree, and that's
    correct: no method here is ever traced by jax.jit, and no SakuraDataset instance is ever
    passed *into* a jitted function. Only jax.Array outputs of `make_batch` (context/target/
    params) cross into the jitted train_step -- the dataset itself lives entirely outside the
    jit boundary, exactly like the notebook's module-level globals did, just without the global
    state. If you ever want to jit `make_batch` itself for speed, `pools`/`train_icon_ids`/
    `test_icon_ids` would need to be passed as explicit jax.Array arguments (not read off
    `self`) since jit tracing does not look inside arbitrary Python objects -- keep
    `icon_imgs`/`base_scales` (plain Python/PIL, viz-only) out of that path entirely.
    """
    pools: jax.Array               # [n_icons, n_pool, 2]
    base_scales: np.ndarray        # [n_icons] -- world units per original pixel, for viz overlay
    icon_imgs: list                # list of PIL images, viz-only, never touched by jit/vmap
    icon_masks: list               # list of [h_i, w_i] bool ink masks (ragged shapes -- can't
                                   # stack), for rasterize_mask ground-truth generation. Not
                                   # precomputed per-instance like intensity_fields: the actual
                                   # occupancy grid depends on the randomly-drawn per-instance
                                   # transform, so it's rasterized on demand (see rasterize_mask).
    train_icon_ids: jax.Array
    test_icon_ids: jax.Array
    point_sizes: list              # list[int], size-bucket sampling (see point_sizes_from_config)

    @classmethod
    def build(cls, config) -> "SakuraDataset":
        """Load all icons, precompute per-icon point pools, and return a ready-to-use dataset.
        Call once after `get_config` and before training / sampling. No flood-fill is applied --
        the ink pixels are the (real, non-zero-width) strokes, so each hollow instance is a
        near-measure-zero-support case on purpose."""
        icon_paths = [os.path.join(config.icon_dir, f"sakura_{i+1}.jpg") for i in range(config.n_icons)]

        rng = np.random.default_rng(config.seed)
        icon_imgs, icon_masks, base_scales, pools_list = [], [], [], []
        for p in icon_paths:
            img, mask, base_scale = load_icon(p, config.canvas_half_extent, config.mask_threshold)
            icon_imgs.append(img)
            icon_masks.append(mask)
            base_scales.append(base_scale)
            pools_list.append(build_pool(mask, base_scale, config.n_pool, rng))

        pools = jnp.array(np.stack(pools_list))          # [n_icons, n_pool, 2]
        base_scales = np.array(base_scales)               # [n_icons]
        train_icon_ids = jnp.array(config.train_icon_ids)
        test_icon_ids = jnp.array(config.test_icon_ids)
        point_sizes = point_sizes_from_config(config)
        print("pools shape:", pools.shape)

        return cls(
            pools=pools,
            base_scales=base_scales,
            icon_imgs=icon_imgs,
            icon_masks=icon_masks,
            train_icon_ids=train_icon_ids,
            test_icon_ids=test_icon_ids,
            point_sizes=point_sizes,
        )

    def make_batch(self, key, config, n_context, n_target, split):
        """Build a batch: `batch_size` instances, each drawn from `split` (pass
        self.train_icon_ids or self.test_icon_ids to control which shapes are eligible). Returns
        (context [B, n_context, 2], target [B, n_target, 2], params [B, 5])."""
        keys = jax.random.split(key, config.batch_size)
        context, target, params = jax.vmap(
            lambda k: _sample_one_instance(k, self.pools, split, config, n_context, n_target)
        )(keys)
        return context, target, params

    def make_training_batch(self, key, config, n_points, split):
        """One training batch: observed clouds [B, n_points, 2] and fresh target points
        [B, n_target_points, 2], both drawn from the SAME instances (see make_batch)."""
        return self.make_batch(key, config, n_points, config.n_target_points, split)

    def sample_instance(self, key, config, split, n_context, n_target):
        """Single instance (not a batch): context/target/params for ONE (icon, transform) draw
        from `split`. Used by eval.py's plotting, which needs the params (icon_id, angle, scale,
        center) to draw the rotated icon overlay -- make_batch discards params at the batch level."""
        return _sample_one_instance(key, self.pools, split, config, n_context, n_target)