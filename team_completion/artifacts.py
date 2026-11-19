"""Version1 NumPy/JSON interchange. No ML-framework imports."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np

SCHEMA = 'pcn_completion_prediction_v1'
COORDINATES = 'as_released'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def development_manifest():
    return json.loads(Path(__file__).with_name('data').joinpath('pcn_cars_development_v1.json').read_text())


def validate_object(object_id, view):
    if object_id not in development_manifest()['object_ids'] or type(view) is not int or view != 0:
        raise ValueError('Use an exact canonical development object ID and integer view0')


def stable_object_seed(base_seed, object_id, view=0):
    """NumPy convention retained from KDE handoff; not Python's randomized hash."""
    validate_object(object_id, view)
    message = json.dumps([int(base_seed), 'val', object_id, view], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:4], 'little')


def _slug(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', value) or value in ['.', '..']:
        raise ValueError('Identity components must be nonempty safe names')
    return value


def export_prediction(root, xyz, *, model_name, model_version, training_seed,
                      inference_seed, object_id, view=0, checkpoint=None,
                      reproducibility=None):
    """Export exactly one unselected sample; returns its prediction.npz path."""
    validate_object(object_id, view)
    model_name, model_version = _slug(model_name), _slug(model_version)
    if training_seed is not None and (type(training_seed) is not int or training_seed < 0):
        raise ValueError('training_seed must be a nonnegative int or None for observation-only methods')
    if type(inference_seed) is not int or not 0 <= inference_seed < 2**32:
        raise ValueError('inference_seed must be an unsigned32-bit base sampling seed')
    a = np.asarray(xyz)
    if a.shape != (16384, 3) or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError('Predictions must be finite float32[16384,3]')
    if checkpoint is not None and (not isinstance(checkpoint, dict) or not checkpoint.get('id') or
                                   not re.fullmatch(r'[0-9a-f]{64}', checkpoint.get('sha256', ''))):
        raise ValueError('Checkpoint identity requires id and sha256')
    artifact_id = _slug(checkpoint['id']) if checkpoint else 'observation_only'
    out = (Path(root) / model_name / model_version / artifact_id /
           f'train_seed_{training_seed if training_seed is not None else "none"}' /
           f'infer_seed_{inference_seed}' / 'val' / object_id / f'view_{view:02d}')
    out.mkdir(parents=True, exist_ok=False)
    a = np.ascontiguousarray(a, dtype='<f4')
    np.savez(out / 'prediction.npz', xyz=a)
    metadata = dict(schema=SCHEMA, model=dict(name=model_name, version=model_version, training_seed=training_seed),
                    inference=dict(seed=inference_seed, reproducibility=reproducibility or {}),
                    object_id=object_id, view=view, split='val', coordinates=COORDINATES,
                    shape=[16384, 3], dtype='float32', checkpoint=checkpoint,
                    dataset=development_manifest()['geometry_id'],
                    xyz_sha256=hashlib.sha256(a.tobytes()).hexdigest(), npz_sha256=digest(out / 'prediction.npz'))
    json_write(out / 'metadata.json', metadata)
    return out / 'prediction.npz'


def load_prediction(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'prediction.npz'
    meta = json.loads(path.with_name('metadata.json').read_text())
    if (meta.get('schema') != SCHEMA or meta.get('coordinates') != COORDINATES or
            meta.get('split') != 'val' or meta.get('shape') != [16384, 3] or meta.get('dtype') != 'float32'):
        raise ValueError('Incompatible prediction contract')
    validate_object(meta['object_id'], meta['view'])
    model, inference = meta.get('model', {}), meta.get('inference', {})
    _slug(model.get('name'));_slug(model.get('version'))
    if model.get('training_seed') is not None and (type(model['training_seed']) is not int or model['training_seed'] < 0):
        raise ValueError('Invalid training seed')
    if type(inference.get('seed')) is not int or not 0 <= inference['seed'] < 2**32:
        raise ValueError('Invalid inference seed')
    if meta.get('dataset') != development_manifest()['geometry_id']:
        raise ValueError('Prediction cohort identity mismatch')
    checkpoint = meta.get('checkpoint')
    if checkpoint is not None:
        _slug(checkpoint.get('id'))
        if not re.fullmatch(r'[0-9a-f]{64}', checkpoint.get('sha256', '')):
            raise ValueError('Invalid checkpoint SHA256')
    if digest(path) != meta['npz_sha256']:
        raise ValueError('Prediction file checksum mismatch')
    with np.load(path, allow_pickle=False) as f:
        if f.files != ['xyz']:
            raise ValueError('Prediction NPZ must contain only xyz')
        xyz = f['xyz']
    if xyz.shape != (16384, 3) or xyz.dtype != np.float32 or not np.isfinite(xyz).all():
        raise ValueError('Invalid predicted geometry')
    if hashlib.sha256(np.ascontiguousarray(xyz, dtype='<f4').tobytes()).hexdigest() != meta['xyz_sha256']:
        raise ValueError('Prediction array checksum mismatch')
    return xyz, meta


def records(root):
    return [p.with_name('prediction.npz') for p in sorted(Path(root).rglob('metadata.json'))]


def export_ply(path, xyz):
    a = np.asarray(xyz)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError('PLY needs finite[N,3] XYZ')
    header = ('ply\nformat binary_little_endian 1.0\n' + f'element vertex {len(a)}\n' +
              'property float x\nproperty float y\nproperty float z\nend_header\n')
    with Path(path).open('xb') as f:
        f.write(header.encode('ascii'))
        f.write(np.ascontiguousarray(a, dtype='<f4').tobytes())
