"""A dependency-light boundary for a teammate's existing KDE implementation."""
import numpy as np


class ObservationCompletionAdapter:
    def __init__(self, complete_valid):
        """complete_valid(valid_xyz, seed=integer) must return float32[16384,3]."""
        self.complete_valid = complete_valid

    def complete(self, partial_xyz, partial_mask=None, *, seed):
        p = np.asarray(partial_xyz)
        if p.ndim != 2 or p.shape[1] != 3 or p.dtype != np.float32:
            raise ValueError('partial_xyz must be float32[N,3]')
        mask = np.ones(len(p), bool) if partial_mask is None else np.asarray(partial_mask)
        if mask.shape != (len(p),) or mask.dtype != np.bool_:
            raise ValueError('partial_mask must be bool[N]')
        valid = p[mask]
        if not len(valid) or not np.isfinite(valid).all():
            raise ValueError('Need at least one finite observed point')
        result = np.asarray(self.complete_valid(valid, seed=int(seed)))
        if result.shape != (16384, 3) or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError('Adapter output must be finite float32[16384,3]')
        return result
