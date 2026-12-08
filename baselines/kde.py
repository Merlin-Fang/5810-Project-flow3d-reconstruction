"""Observation-only 3D Gaussian KDE, frozen Scott bandwidth, native coordinates.

The ordinary path is scipy.stats.gaussian_kde(..., bw_method='scott').
Degenerate observations use the SAME equal-weight Gaussian mixture, original
centers and Scott factor, with an explicitly bounded covariance ridge. No
coordinates are aligned, normalized, filtered, projected or moved.
"""
import time
import numpy as np
import scipy
from scipy.stats import gaussian_kde

VERSION = 'scott_observation_v1'
OUTPUT_POINTS = 16384
POLICY = dict(
    bandwidth='scott', dimension=3, factor='n_valid**(-1/7)',
    weights='uniform over original valid observation centers',
    near_singular_eigenvalue_ratio=1e-10,
    ridge_relative_to_largest_covariance_eigenvalue=1e-8,
    ridge_absolute_variance_floor=1e-12,
    regularization='Only if n<4, lambda_min<=1e-10*lambda_max, or ordinary Cholesky fails: C+lambda*I, lambda=max(1e-8*lambda_max,1e-12). No retries with larger ridge.',
    zero_spread_policy='C=0 for a single/repeated point; same absolute variance floor, kernel SD<=1e-6 native units',
    no_GT=True, no_postprocessing=True)


class ObservationGaussianKDE:
    """Callable compatible with ObservationCompletionAdapter(complete_valid).

    last_metadata records the most recent call; use one instance per sequential
    stream, or separate instances for concurrent calls. Seeds are explicit.
    """
    def __init__(self):
        self.last_metadata = None

    def __call__(self, valid_xyz, *, seed):
        start = time.perf_counter()
        p = np.asarray(valid_xyz)
        if p.ndim != 2 or p.shape[1] != 3 or p.dtype != np.float32 or not len(p) or not np.isfinite(p).all():
            raise ValueError('KDE requires finite nonempty float32[N,3] valid observations')
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError('KDE seed must be a nonnegative integer')
        points = p.astype(np.float64)
        n = len(points)
        covariance = np.cov(points, rowvar=False, ddof=1) if n > 1 else np.zeros((3, 3), np.float64)
        eig = np.linalg.eigvalsh(covariance)
        largest = max(float(eig[-1]), 0.)
        regularized = n < 4 or eig[0] <= POLICY['near_singular_eigenvalue_ratio'] * largest
        reason = 'n<4 or singular/near-singular observation covariance' if regularized else None
        kernel = None
        if not regularized:
            try:
                kernel = gaussian_kde(points.T, bw_method='scott')
            except np.linalg.LinAlgError:
                regularized = True
                reason = 'scipy ordinary covariance factorization failed'
        ridge = max(largest * 1e-8, 1e-12) if regularized else 0.
        factor = n ** (-1. / 7.) if regularized else float(kernel.factor)
        effective_covariance = covariance + ridge * np.eye(3)
        kernel_covariance = effective_covariance * factor ** 2 if regularized else kernel.covariance
        # Fail rather than silently introducing more smoothing or another model.
        if regularized:
            np.linalg.cholesky(kernel_covariance)
        fit_seconds = time.perf_counter() - start
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        sample_start = time.perf_counter()
        if regularized:
            # Exact equal-weight Gaussian-mixture sampler: the same construction
            # as scipy gaussian_kde.resample, with original centers and ridge C.
            noise = rng.multivariate_normal(np.zeros(3), kernel_covariance, size=OUTPUT_POINTS)
            centers = rng.choice(n, size=OUTPUT_POINTS, p=np.full(n, 1. / n))
            prediction = (points[centers] + noise).astype(np.float32)
        else:
            prediction = kernel.resample(size=OUTPUT_POINTS, seed=rng).T.astype(np.float32)
        sample_seconds = time.perf_counter() - sample_start
        if prediction.shape != (OUTPUT_POINTS, 3) or not np.isfinite(prediction).all():
            raise FloatingPointError('KDE prediction was nonfinite or had an invalid shape; no replacement applied')
        self.last_metadata = dict(
            implementation='scipy.stats.gaussian_kde' if not regularized else 'explicit equal-weight Gaussian KDE with bounded covariance ridge',
            version=VERSION, n_valid=n, output_points=OUTPUT_POINTS,
            bandwidth='scott', scott_factor=factor, observation_covariance=covariance.tolist(),
            observation_covariance_eigenvalues=eig.tolist(), kernel_covariance=kernel_covariance.tolist(),
            regularized=bool(regularized), regularization_reason=reason, ridge_variance=ridge,
            regularization_policy=POLICY, derived_seed=int(seed), rng='numpy.random.Generator(PCG64)',
            numpy_version=np.__version__, scipy_version=scipy.__version__,
            fit_seconds=fit_seconds, sample_seconds=sample_seconds,
            fit_and_sample_seconds=time.perf_counter()-start,
            GT_used=False, coordinates='as_released', postprocessing='none')
        return np.ascontiguousarray(prediction)
