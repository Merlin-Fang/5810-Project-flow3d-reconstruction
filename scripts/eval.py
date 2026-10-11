"""Thin evaluation entry: restore a checkpoint, report held-out Chamfer Distance on the train
icons (unseen rotation/scale) and the test icons (unseen shape identity) separately, and plot
generated samples against the actual (rotated/scaled) icon.

Two genuinely different Chamfer checks:
  1. Train icons, unseen rotation/scale -- same shapes the model trained on, new transform draws.
  2. Test icons, never seen during training -- the real generalization question; expect this to be
     noticeably worse, which is itself informative rather than a failure.

Checkpoints live under run_dir/checkpoints/{rolling,permanent}/ (orbax), not a flat model.msgpack.
This restores whichever of the two managers holds the latest step, exactly as a resume would, and
reloads config.json so eval matches the run's actual hyperparameters.

Plotting stays in this file rather than a separate viz.py: it's a small amount of code, only ever
used from here, and doesn't justify its own module.
"""

import json
import os
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import ml_collections
import matplotlib.pyplot as plt
from PIL import Image

from src.utils import build_checkpoint_managers, latest_manager, chamfer_distance, load_model
from . import data

from src.models import build_model, sample


def eval_model(model, key, config, make_batch_fn, split, n_clouds=None, n_points=None):
    """Draws `n_clouds` instances from `split`, encodes each, generates `n_points` samples,
    and compares against `n_points` FRESH ground-truth points from the SAME instance (disjoint
    from the context, see make_batch) via Chamfer Distance.

    `split` controls what this call actually measures: pass the train split for the
    within-training-domain check (unseen rotation/scale on seen shapes), or the test split for
    the unseen-shape generalization check."""
    n_clouds = config.eval_n_clouds if n_clouds is None else n_clouds
    n_points = config.eval_n_points if n_points is None else n_points

    k_batch, k_gen = jax.random.split(key)
    context_clouds, real_points, params = make_batch_fn(k_batch, config, n_points, n_points, split)
    context_clouds, real_points = context_clouds[:n_clouds], real_points[:n_clouds]

    c = model.encoder(context_clouds)
    gen_keys = jax.random.split(k_gen, n_clouds)

    per_cloud_cd = []
    for i in range(n_clouds):
        gen_i = sample(model, config, c[i], gen_keys[i], n_points)
        per_cloud_cd.append(chamfer_distance(gen_i, real_points[i]))
    per_cloud_cd = jnp.stack(per_cloud_cd)

    return float(jnp.mean(per_cloud_cd)), np.asarray(per_cloud_cd)


def _draw_instance_overlay(ax, dataset, icon_id, angle, scale, center, points, color, point_label):
    """Rotate/scale the ORIGINAL icon image by the instance's transform and use it as a
    background, matching the same rotation convention as `apply_transform`. Private."""
    img = dataset.icon_imgs[icon_id]
    img_rot = img.rotate(float(np.degrees(angle)), resample=Image.BICUBIC, expand=True, fillcolor=255)
    new_w, new_h = img_rot.size
    half_w = (new_w / 2.0) * dataset.base_scales[icon_id] * scale
    half_h = (new_h / 2.0) * dataset.base_scales[icon_id] * scale
    extent = [center[0] - half_w, center[0] + half_w, center[1] - half_h, center[1] + half_h]
    ax.imshow(np.array(img_rot), cmap="gray", extent=extent, origin="upper", alpha=0.35)
    ax.scatter(points[:, 0], points[:, 1], s=6, alpha=0.6, color=color, label=point_label)


def plot_generated_samples(model, config, split="test", n_show=4, n_gen=800, n_context=50, seed_key=None, dataset=None):
    """Notebook-facing: builds the dataset internally (loads icons + pools fresh) so callers
    only need a model + config; pass `dataset` to reuse an already-built one instead (train.py's
    periodic snapshots do, to avoid reloading icons/pools mid-run). `split` is the string "train"
    or "test". Returns the Figure; Jupyter renders it if it's the last expression in a cell.

    3 rows per instance shown:
    row 0 = input context cloud (plain scatter)
    row 1 = generated samples (plain scatter, no ground-truth overlay -- unbiased look)
    row 2 = generated samples overlaid on the actual (rotated/scaled) icon image"""
    dataset = data.SakuraDataset.build(config) if dataset is None else dataset
    split_ids = dataset.train_icon_ids if split == "train" else dataset.test_icon_ids
    seed_key = jax.random.key(config.seed) if seed_key is None else seed_key

    keys = jax.random.split(seed_key, n_show)
    fig, axes = plt.subplots(3, n_show, figsize=(4 * n_show, 13.5))
    for i in range(n_show):
        ctx, _, params = dataset.sample_instance(keys[i], config, split_ids, n_context, config.n_target_points)
        icon_id, angle, scale, cx, cy = (float(p) for p in params)
        icon_id = int(icon_id)
        ctx = np.asarray(ctx)
        c = model.encoder(ctx[None, :, :])[0]
        gen = np.asarray(sample(model, config, c, keys[i], n_gen))

        ax = axes[0, i]
        ax.scatter(ctx[:, 0], ctx[:, 1], s=6, alpha=0.6, color="C0")
        ax.set_title(f"icon {icon_id+1}  angle={np.degrees(angle):.0f}°  scale={scale:.2f}\nn_ctx={n_context}", fontsize=10)

        ax = axes[1, i]
        ax.scatter(gen[:, 0], gen[:, 1], s=6, alpha=0.6, color="C1")
        ax.set_title("generated samples (no overlay)", fontsize=10)

        ax = axes[2, i]
        _draw_instance_overlay(ax, dataset, icon_id, angle, scale, (cx, cy), ctx, "C0", "input")
        _draw_instance_overlay(ax, dataset, icon_id, angle, scale, (cx, cy), gen, "C1", "generated")
        ax.set_title("generated vs. actual icon", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)

        for a in (axes[0, i], axes[1, i], axes[2, i]):
            a.set_aspect("equal"); a.set_xlim(-3, 3); a.set_ylim(-3, 3)

    axes[0, 0].set_ylabel("input", fontsize=12)
    axes[1, 0].set_ylabel("generated", fontsize=12)
    axes[2, 0].set_ylabel("generated + icon", fontsize=12)
    fig.suptitle(f"{split.capitalize()} icons (n_context={n_context})")
    fig.tight_layout()
    return fig


def run(config, run_dir):
    """Restore the latest checkpoint under `run_dir`, print train- vs test-icon Chamfer, and
    save one figure per (split, n_context) under run_dir/images/, named with the restored
    checkpoint step. Plot settings (n_show, n_gen, n_context_values) come from config. Returns
    {"train": (mean, per_cloud), "test": (mean, per_cloud), "figures": {(split, n_context):
    Figure}}. `config.json` in `run_dir`, when present, is treated as the source of truth and
    overrides the passed `config`."""
    n_show = config.n_show
    n_gen = config.n_gen
    n_context_values = config.n_context_values

    cfg_path = Path(run_dir, "config.json")
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text())
        saved.pop("run_id", None)
        saved.pop("wandb_run_id", None)
        config = ml_collections.ConfigDict(saved)

    dataset = data.SakuraDataset.build(config)
    model = build_model(config)

    # A second (cheap, metadata-only -- no array I/O) manager lookup just to get the step number
    # for the image filenames below; load_model does its own equivalent lookup internally to
    # actually restore the params (and never needs the optimizer -- see its docstring).
    rolling_manager, permanent_manager = build_checkpoint_managers(
        run_dir, config.rolling_max_to_keep, config.permanent_max_to_keep, create=False)
    restore_step, manager = latest_manager([rolling_manager, permanent_manager])
    if manager is None:
        raise FileNotFoundError(f"no checkpoint under {run_dir}/checkpoints to evaluate")
    model = load_model(model, run_dir)

    key = jax.random.key(config.seed)
    key, k_train_eval, k_test_eval = jax.random.split(key, 3)
    train_cd, train_per_cloud = eval_model(model, k_train_eval, config, dataset.make_batch, dataset.train_icon_ids)
    test_cd, test_per_cloud = eval_model(model, k_test_eval, config, dataset.make_batch, dataset.test_icon_ids)

    print(f"held-out CD, TRAIN icons (unseen rotation/scale): {train_cd:.4f}")
    print("  per-cloud:", np.round(train_per_cloud, 4))
    print(f"held-out CD, TEST icons  (unseen shape identity): {test_cd:.4f}")
    print("  per-cloud:", np.round(test_per_cloud, 4))

    # ---- plots: one per (split, n_context), saved under run_dir/images/, named with the
    # restored checkpoint step so eval runs against different checkpoints don't clobber each
    # other. Re-uses `dataset` and `model` already loaded above, rather than going through the
    # notebook-facing plot_generated_samples (which rebuilds the dataset every call).
    images_dir = os.path.join(run_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    figures = {}
    for split_name, split_ids in [("train", dataset.train_icon_ids), ("test", dataset.test_icon_ids)]:
        for n_ctx in n_context_values:
            key, k_viz = jax.random.split(key)
            keys = jax.random.split(k_viz, n_show)
            fig, axes = plt.subplots(3, n_show, figsize=(4 * n_show, 13.5))
            for i in range(n_show):
                ctx, _, params = dataset.sample_instance(keys[i], config, split_ids, n_ctx, config.n_target_points)
                icon_id, angle, scale, cx, cy = (float(p) for p in params)
                icon_id = int(icon_id)
                ctx = np.asarray(ctx)
                c = model.encoder(ctx[None, :, :])[0]
                gen = np.asarray(sample(model, config, c, keys[i], n_gen))

                ax = axes[0, i]
                ax.scatter(ctx[:, 0], ctx[:, 1], s=6, alpha=0.6, color="C0")
                ax.set_title(f"icon {icon_id+1}  angle={np.degrees(angle):.0f}°  scale={scale:.2f}\nn_ctx={n_ctx}", fontsize=10)

                ax = axes[1, i]
                ax.scatter(gen[:, 0], gen[:, 1], s=6, alpha=0.6, color="C1")
                ax.set_title("generated samples (no overlay)", fontsize=10)

                ax = axes[2, i]
                _draw_instance_overlay(ax, dataset, icon_id, angle, scale, (cx, cy), ctx, "C0", "input")
                _draw_instance_overlay(ax, dataset, icon_id, angle, scale, (cx, cy), gen, "C1", "generated")
                ax.set_title("generated vs. actual icon", fontsize=10)
                ax.legend(loc="upper right", fontsize=8)

                for a in (axes[0, i], axes[1, i], axes[2, i]):
                    a.set_aspect("equal"); a.set_xlim(-3, 3); a.set_ylim(-3, 3)

            axes[0, 0].set_ylabel("input", fontsize=12)
            axes[1, 0].set_ylabel("generated", fontsize=12)
            axes[2, 0].set_ylabel("generated + icon", fontsize=12)
            fig.suptitle(f"{split_name.capitalize()} icons (n_context={n_ctx}) -- step {restore_step}")
            fig.tight_layout()

            fname = f"step{restore_step}_{split_name}_nctx{n_ctx}.png"
            fig.savefig(os.path.join(images_dir, fname), dpi=150, bbox_inches="tight")
            figures[(split_name, n_ctx)] = fig

    return {
        "train": (train_cd, train_per_cloud),
        "test": (test_cd, test_per_cloud),
        "figures": figures,
    }