"""Light handoff tests; optional GPU replay requires explicit weights/data paths."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from team_completion.artifacts import (development_manifest, export_prediction, load_prediction,
                                       export_ply, stable_object_seed)
from team_completion.adapters import ObservationCompletionAdapter

OBJ = development_manifest()['object_ids'][0]


class ArtifactTests(unittest.TestCase):
    def export(self, root, xyz=None):
        return export_prediction(root, np.zeros((16384, 3), np.float32) if xyz is None else xyz,
                                 model_name='format_mock', model_version='v1', training_seed=None,
                                 inference_seed=2026, object_id=OBJ, reproducibility=dict(rng='NumPy'))

    def test_export_reload_identity_dtype_and_seed_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            xyz = np.random.default_rng(1).normal(size=(16384, 3)).astype('f')
            path = self.export(root, xyz);actual, meta = load_prediction(path)
            np.testing.assert_array_equal(actual, xyz)
            self.assertEqual(meta['model']['training_seed'], None)
            self.assertEqual(meta['inference']['seed'], 2026)
            self.assertEqual((meta['object_id'], meta['view']), (OBJ, 0))
            self.assertEqual(actual.dtype, np.float32)

    def test_bad_shapes_dtypes_finiteness_and_unknown_ids_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            for a in [np.zeros((2048, 3), np.float32), np.zeros((16384, 3), np.float64), np.full((16384, 3), np.nan, np.float32)]:
                with self.assertRaises(ValueError):self.export(root, a)
            with self.assertRaises(ValueError):stable_object_seed(2026, '02958343/unknown')
            with self.assertRaises(ValueError):stable_object_seed(2026, OBJ, 1)

    def test_existing_prediction_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            self.export(root)
            with self.assertRaises(FileExistsError):self.export(root)

    def test_prediction_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.export(root)
            with path.open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):load_prediction(path)

    def test_ply_and_npy_are_downstream_readable(self):
        with tempfile.TemporaryDirectory() as root:
            xyz = np.random.default_rng(4).normal(size=(16384, 3)).astype('f')
            path = Path(root) / 'p.ply';export_ply(path, xyz)
            header, body = path.read_bytes().split(b'end_header\n', 1)
            self.assertIn(b'element vertex 16384', header)
            np.testing.assert_array_equal(np.frombuffer(body, dtype='<f4').reshape(-1, 3), xyz)
            np.save(Path(root) / 'p.npy', xyz);np.testing.assert_array_equal(np.load(Path(root) / 'p.npy'), xyz)

    def test_observation_adapter_ignores_masked_padding(self):
        captured = []
        def mock(valid, *, seed):
            captured.append(valid.copy());rng = np.random.default_rng(seed)
            return valid[rng.integers(0, len(valid), 16384)]
        adapter = ObservationCompletionAdapter(mock)
        p = np.array([[1, 2, 3], [4, 5, 6], [999, 999, 999]], np.float32);mask = np.array([1, 1, 0], bool)
        a = adapter.complete(p, mask, seed=2026);p[-1] = -999
        np.testing.assert_array_equal(a, adapter.complete(p, mask, seed=2026))
        np.testing.assert_array_equal(captured[0], p[:2])
        with self.assertRaises(ValueError):adapter.complete(p, np.zeros(3, bool), seed=2026)

    def test_equal_weight_canonical_evaluation_and_full_cohort_guard(self):
        from team_completion.evaluation import evaluate
        class Data:
            val_ids = development_manifest()['object_ids'][:2]
            def ground_truth(self, split, object_id):return np.ones((16384, 3), np.float32)
        with tempfile.TemporaryDirectory() as root:
            self.export(Path(root) / 'pred')
            with patch('team_completion.evaluation.load_development_data', return_value=Data()):
                with self.assertRaises(ValueError):evaluate(Path(root)/'pred', 'unused', Path(root)/'full')
                summary = evaluate(Path(root)/'pred', 'unused', Path(root)/'subset', require_full=False)[0]
            self.assertAlmostEqual(summary['chamfer_l1'], np.sqrt(3))
            self.assertAlmostEqual(summary['chamfer_l2'], 3.)
            self.assertFalse(summary['full_development_cohort'])

    def test_duplicate_sample_is_not_oracle_selected(self):
        from team_completion.evaluation import evaluate
        class Data:val_ids = [OBJ]
        with tempfile.TemporaryDirectory() as root:
            path = self.export(Path(root)/'pred');shutil.copytree(path.parent, Path(root)/'pred/duplicate')
            with patch('team_completion.evaluation.load_development_data', return_value=Data()):
                with self.assertRaises(ValueError):evaluate(Path(root)/'pred', 'unused', Path(root)/'scores')

    def test_different_weight_hashes_cannot_be_mixed_into_one_cohort(self):
        from team_completion.evaluation import evaluate
        class Data:val_ids = development_manifest()['object_ids'][:2]
        with tempfile.TemporaryDirectory() as root:
            for i, obj in enumerate(Data.val_ids):
                export_prediction(root, np.zeros((16384, 3), np.float32), model_name='example', model_version='v1', training_seed=0,
                                  inference_seed=2026, object_id=obj, checkpoint=dict(id='same_name', sha256=str(i)*64))
            with patch('team_completion.evaluation.load_development_data', return_value=Data()):
                with self.assertRaises(ValueError):evaluate(root, 'unused', Path(root)/'scores')

    def test_lightweight_imports_with_ML_frameworks_blocked(self):
        program = '''
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,*args):
  if name.split('.')[0] in ['jax','flax','optax','orbax','torch','wandb']:
   raise AssertionError('Unexpected ML dependency: '+name)
sys.meta_path.insert(0,Block())
import team_completion
from team_completion import artifacts,adapters,evaluation
from src.flow3d.evaluation.metrics import chamfer_distance
from data_processing import PointCloudDataset
assert not any(n.split('.')[0] in ['jax','flax','optax','orbax','torch','wandb'] for n in sys.modules)
'''
        subprocess.run([sys.executable, '-c', program], check=True, cwd=Path(__file__).resolve().parents[1])


@unittest.skipUnless(os.environ.get('CVAE16K_WEIGHTS') and os.environ.get('PCN_CARS_DIR'),
                     'Optional GPU replay: set CVAE16K_WEIGHTS and PCN_CARS_DIR explicitly')
class PublicCVAEGPUReplay(unittest.TestCase):
    def test_audited_output_mask_replay_and_inference_only_bundle(self):
        import jax
        from team_completion import load_cvae_predictor
        from team_completion.cvae import object_key
        from team_completion.evaluation import load_development_data
        reference = json.loads(Path(__file__).resolve().parents[1].joinpath('team_completion/data/cvae16k_seed0_u050000.json').read_text())
        data = load_development_data(os.environ['PCN_CARS_DIR']);ex = data.example('val', OBJ, view=0)
        p = np.zeros((1, 2048, 3), np.float32);mask = np.zeros((1, 2048), bool)
        p[0, :len(ex.observation)] = ex.observation;mask[0, :len(ex.observation)] = True
        predictor = load_cvae_predictor(checkpoint_path=os.environ['CVAE16K_WEIGHTS'])
        key = object_key(2026, OBJ)[None];a = np.asarray(predictor(p, mask, key))
        self.assertEqual(a.shape, (1, 16384, 3));self.assertEqual(a.dtype, np.float32)
        self.assertEqual(hashlib.sha256(a[0].tobytes()).hexdigest(), reference['audited_examples'][0]['prediction_xyz_sha256'])
        np.testing.assert_array_equal(a, np.asarray(predictor(p, mask, key)))
        p[~mask] = 12345.;np.testing.assert_array_equal(a, np.asarray(predictor(p, mask, key)))
        self.assertFalse(predictor.metadata['posterior_parameters_included'])


if __name__ == '__main__':unittest.main()
