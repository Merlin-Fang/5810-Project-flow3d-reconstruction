"""Canonical NumPy/JSON geometry with a nullable deterministic-seed extension."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from team_completion.artifacts import (export_prediction, load_prediction, validate_object,
                                       development_manifest, COORDINATES, digest)
from .common import atomic


def export(root, xyz, *, model_name, training_seed, object_id, checkpoint, inference_seed=None, reproduction=None):
    if inference_seed is not None:
        return export_prediction(root, xyz, model_name=model_name, model_version='ablation_v1',
            training_seed=training_seed, inference_seed=inference_seed, object_id=object_id,
            checkpoint=checkpoint, reproducibility=reproduction)
    validate_object(object_id, 0)
    a = np.asarray(xyz)
    assert a.shape == (16384, 3) and a.dtype == np.float32 and np.isfinite(a).all()
    assert len(checkpoint['sha256']) == 64
    path = (Path(root) / model_name / 'ablation_v1' / checkpoint['id'] /
            f'train_seed_{training_seed}' / 'infer_deterministic' / 'val' / object_id / 'view_00')
    path.mkdir(parents=True, exist_ok=False)
    a = np.ascontiguousarray(a, dtype='<f4')
    np.savez(path / 'prediction.npz', xyz=a)
    meta = dict(schema='pcn_completion_prediction_v2', model=dict(name=model_name, version='ablation_v1', training_seed=training_seed),
                inference=dict(seed=None, reproducibility=dict(reproduction or {}, deterministic=True)),
                object_id=object_id, view=0, split='val', coordinates=COORDINATES, shape=[16384, 3],
                dtype='float32', checkpoint=checkpoint, dataset=development_manifest()['geometry_id'],
                xyz_sha256=hashlib.sha256(a.tobytes()).hexdigest(), npz_sha256=digest(path / 'prediction.npz'))
    atomic(path / 'metadata.json', meta)
    return path / 'prediction.npz'


def load(path):
    import json
    path = Path(path)
    meta = json.loads(path.with_name('metadata.json').read_text())
    if meta['schema'] != 'pcn_completion_prediction_v2':
        return load_prediction(path)
    assert meta['inference']['seed'] is None and meta['inference']['reproducibility']['deterministic'] is True
    validate_object(meta['object_id'], meta['view'])
    assert meta['coordinates'] == COORDINATES and meta['dataset'] == development_manifest()['geometry_id']
    assert meta['split'] == 'val' and meta['shape'] == [16384, 3] and meta['dtype'] == 'float32'
    assert digest(path) == meta['npz_sha256']
    with np.load(path, allow_pickle=False) as f:
        assert f.files == ['xyz']; a = f['xyz']
    assert a.shape == (16384, 3) and a.dtype == np.float32 and np.isfinite(a).all()
    assert hashlib.sha256(np.ascontiguousarray(a, dtype='<f4').tobytes()).hexdigest() == meta['xyz_sha256']
    return a, meta


def csv_write(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader(); writer.writerows(rows)
