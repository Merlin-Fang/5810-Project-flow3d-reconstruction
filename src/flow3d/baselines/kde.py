"""Observation-only 3D Gaussian KDE baseline; no FM or GPU dependencies."""

import hashlib
import json
from numbers import Integral, Real

import numpy as np
import scipy
from scipy.stats import gaussian_kde


def object_seed(object_id, *, base_seed=2026, split="val", view=0):
    """Return the team's uint32 SHA256 seed for a canonical PCN object ID."""
    if split not in ("train", "val"):
        raise ValueError("KDE work is restricted to train/validation")
    if (not isinstance(object_id, str) or not object_id.startswith("02958343/")
            or len(object_id.split("/")) != 2 or not object_id.split("/")[1]):
        raise ValueError("object_id must be canonical: 02958343/<model_id>")
    for name, value in (("base_seed", base_seed), ("view", view)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if view > 7 or (split == "val" and view != 0):
        raise ValueError("use released train views 00-07 or validation view00")
    payload = json.dumps([int(base_seed), split, object_id, int(view)], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "little")


def densify_kde(observation, n_points=16384, *, bandwidth="scott", seed=2026,
                return_info=False):
    """Fit to partial XYZ only and sample a complete-size cloud in native units.

    ``bandwidth`` is Scott's rule (default), Silverman's rule, or a positive
    scipy.stats.gaussian_kde covariance factor, not an XYZ noise standard deviation.
    No target, alignment, normalization, or point truncation is used.

    A covariance eigenvalue ratio below 1e-10 triggers reproducible input jitter.
    Jitter standard deviations tried are 1e-6, 1e-5, 1e-4, and 1e-3 times the
    scan's RMS radius. Each retry starts from the original scan. This changes only
    the private fitting copy; the caller's observation remains unchanged. Scans
    with no spatial extent, fewer than four points, or unrecoverable covariance
    raise ValueError. Callers must report these failures rather than omit objects.

    Returns float64 [n_points, 3]. With return_info=True, returns (points, info),
    including bandwidth, RNG, seed, regularization and kernel covariance records.
    """
    points = np.asarray(observation)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 4
            or points.dtype.kind not in "iuf" or not np.isfinite(points).all()):
        raise ValueError("observation must be finite numeric [N, 3] with N >= 4")
    if isinstance(n_points, bool) or not isinstance(n_points, Integral) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(bandwidth, str):
        if bandwidth not in ("scott", "silverman"):
            raise ValueError("bandwidth must be scott, silverman or a positive factor")
        policy = bandwidth
    else:
        if (isinstance(bandwidth, bool) or not isinstance(bandwidth, Real)
                or not np.isfinite(bandwidth) or bandwidth <= 0):
            raise ValueError("bandwidth must be scott, silverman or a positive factor")
        bandwidth = float(bandwidth)
        policy = "fixed_factor"

    points = points.astype(np.float64, copy=True)
    centered = points - points.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scan must have finite, nonzero spatial extent")
    jitter_stream, sampling_stream = np.random.SeedSequence(int(seed)).spawn(2)
    jitter_rng = np.random.default_rng(jitter_stream)
    sample_rng = np.random.default_rng(sampling_stream)
    # Reuse a fixed draw across retries, scaled only by the documented levels.
    jitter = jitter_rng.standard_normal(points.shape)
    density = None
    for relative_jitter in (0.0, 1e-6, 1e-5, 1e-4, 1e-3):
        fitting = points if relative_jitter == 0 else points + jitter * (scale * relative_jitter)
        eigenvalues = np.linalg.eigvalsh(np.cov(fitting, rowvar=False))
        if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= eigenvalues[-1] * 1e-10:
            continue
        try:
            density = gaussian_kde(fitting.T, bw_method=bandwidth)
        except np.linalg.LinAlgError:
            continue
        break
    if density is None:
        raise ValueError("KDE covariance failed after bounded partial-only jitter")
    generated = density.resample(size=int(n_points), seed=sample_rng).T
    if generated.shape != (n_points, 3) or not np.isfinite(generated).all():
        raise FloatingPointError("KDE generated invalid coordinates")
    info = {
        "method": "scipy.stats.gaussian_kde", "bandwidth_policy": policy,
        "bandwidth_factor": float(density.factor), "seed": int(seed),
        "rng": "numpy.random.Generator(PCG64); SeedSequence.spawn: jitter=0, sampling=1",
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "n_input": len(points), "n_output": int(n_points),
        "scan_rms_radius": scale, "relative_jitter": relative_jitter,
        "jitter_std": scale * relative_jitter, "max_relative_jitter": 1e-3,
        "minimum_covariance_eigenvalue_ratio": 1e-10,
        "kernel_covariance": density.covariance.tolist(),
    }
    return (generated, info) if return_info else generated
