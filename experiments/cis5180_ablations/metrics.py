"""Shared canonical Chamfer and explicitly defined geometric proxies; CPU only."""
import numpy as np
from scipy.spatial import cKDTree
from src.flow3d.evaluation.metrics import chamfer_distance


def proportions(xyz):
    # Native Y is up: X=length, Z=width, Y=height. Robust central-90% spans.
    span = np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0)
    full = np.ptp(xyz, axis=0)
    return dict(length=float(span[0]), width=float(span[2]), height=float(span[1]),
                bbox_length=float(full[0]), bbox_width=float(full[2]), bbox_height=float(full[1]))


def score(prediction, target, partial):
    assert prediction.shape == target.shape == (16384, 3)
    result = chamfer_distance(prediction, target)
    distance = cKDTree(prediction).query(target, workers=1)[0]
    observed = cKDTree(partial).query(target, workers=1)[0]
    missing = observed > .03
    lower = target[:, 1] <= np.percentile(target[:, 1], 25)
    for threshold, suffix in [(.02, '002'), (.04, '004')]:
        result['coverage_' + suffix] = float((distance < threshold).mean())
        result['missing_coverage_' + suffix] = float((distance[missing] < threshold).mean()) if missing.any() else None
        result['lower_coverage_' + suffix] = float((distance[lower] < threshold).mean())
    result.update(proportions(prediction))
    return result


def summarize(rows):
    keys = ['chamfer_l1', 'chamfer_l2', 'prediction_to_target', 'target_to_prediction',
            'coverage_002', 'coverage_004', 'missing_coverage_002', 'missing_coverage_004',
            'lower_coverage_002', 'lower_coverage_004']
    return dict(n_objects=len(rows), **{k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in keys},
                median_CD_L1=float(np.median([r['chamfer_l1'] for r in rows])),
                per_car_SD_CD_L1=float(np.std([r['chamfer_l1'] for r in rows], ddof=1)))


def paired(delta, seed=5180):
    x = np.asarray(delta, float); rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(1)
    return dict(mean=float(x.mean()), median=float(np.median(x)), fraction_negative=float((x < 0).mean()),
                bootstrap_CI95=np.percentile(boot, [2.5, 97.5]).tolist(),
                caveat='Paired object bootstrap, conditional on these trained checkpoints; not training-family uncertainty.')


def variation(predictions, targets):
    p = np.array([[proportions(x)[k] for k in ['length', 'width', 'height']] for x in predictions])
    g = np.array([[proportions(x)[k] for k in ['length', 'width', 'height']] for x in targets])
    return dict(axes=['length_X', 'width_Z', 'height_Y'], spans='95th minus 5th percentile',
                Pearson=[float(np.corrcoef(p[:, i], g[:, i])[0, 1]) for i in range(3)],
                predicted_SD=np.std(p, axis=0, ddof=1).tolist(), GT_SD=np.std(g, axis=0, ddof=1).tolist(),
                predicted_to_GT_SD_ratio=(np.std(p, axis=0, ddof=1) / np.std(g, axis=0, ddof=1)).tolist())
