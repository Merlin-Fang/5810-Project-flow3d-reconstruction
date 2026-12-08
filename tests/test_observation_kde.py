"""Bounded numerical/interface tests for the actual KDE, not a format mock."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
import numpy as np
from scipy.stats import gaussian_kde
from baselines.kde import ObservationGaussianKDE, POLICY
from team_completion.adapters import ObservationCompletionAdapter
from team_completion.artifacts import export_prediction,load_prediction,stable_object_seed,development_manifest
from team_completion.evaluation import evaluate

class KDETests(unittest.TestCase):
    def setUp(self):
        self.points=np.random.default_rng(9).normal(size=(128,3)).astype(np.float32)*np.array([.2,.1,.05],np.float32)
        self.kde=ObservationGaussianKDE();self.adapter=ObservationCompletionAdapter(self.kde)

    def test_reference_scott_sampler_and_covariance(self):
        actual=self.adapter.complete(self.points,seed=2026)
        reference=gaussian_kde(self.points.astype(np.float64).T,bw_method='scott')
        expected=reference.resample(16384,seed=np.random.Generator(np.random.PCG64(2026))).T.astype(np.float32)
        np.testing.assert_array_equal(actual,expected)
        self.assertFalse(self.kde.last_metadata['regularized'])
        np.testing.assert_allclose(self.kde.last_metadata['kernel_covariance'],np.cov(self.points.astype(np.float64).T)*len(self.points)**(-2/7),rtol=1e-14)
        # Independent moment identity of an empirical-center Gaussian mixture.
        expected_cov=np.cov(self.points.astype(np.float64).T)*((len(self.points)-1)/len(self.points)+len(self.points)**(-2/7))
        covariance_se=np.sqrt((np.outer(np.diag(expected_cov),np.diag(expected_cov))+expected_cov**2)/len(actual))
        self.assertLess(float(np.max(np.abs(np.cov(actual.T)-expected_cov)/covariance_se)),5.)
        self.assertEqual(actual.shape,(16384,3));self.assertEqual(actual.dtype,np.float32)

    def test_masked_nan_padding_and_deterministic_replay(self):
        plain=self.adapter.complete(self.points,seed=21)
        padded=np.concatenate([self.points,np.full((11,3),np.nan,np.float32)]);mask=np.arange(len(padded))<len(self.points)
        np.testing.assert_array_equal(self.adapter.complete(padded,mask,seed=21),plain)
        np.testing.assert_array_equal(self.adapter.complete(self.points,seed=21),plain)
        self.assertFalse(np.array_equal(plain,self.adapter.complete(self.points,seed=22)))

    def test_different_inputs_and_no_hidden_alignment(self):
        a=self.adapter.complete(self.points,seed=11);shift=np.array([.3,-.2,.1],np.float32)
        b=self.adapter.complete(self.points+shift,seed=11)
        self.assertFalse(np.array_equal(a,b));np.testing.assert_allclose(b-a, np.broadcast_to(shift,b.shape),atol=1e-7)
        self.assertLess(np.max(np.abs(a.mean(0)-self.points.mean(0))),.006)

    def test_singular_near_singular_single_point_and_bounded_ridge(self):
        plane=self.points.copy();plane[:,2]=.03
        near=self.points.copy();near[:,2]*=1e-8
        line=np.repeat(np.arange(15,dtype=np.float32)[:,None],3,axis=1)*.001
        for points in [plane,near,line,np.zeros((8,3),np.float32),np.array([[.1,.2,.3]],np.float32)]:
            with self.subTest(n=len(points),span=float(np.ptp(points))):
                a=self.adapter.complete(points,seed=5);meta=self.kde.last_metadata.copy()
                self.assertTrue(meta['regularized']);self.assertTrue(np.isfinite(a).all())
                self.assertEqual(meta['ridge_variance'],max(max(meta['observation_covariance_eigenvalues'])*1e-8,1e-12))
                np.testing.assert_array_equal(a,self.adapter.complete(points,seed=5))
                self.assertLessEqual(meta['ridge_variance'],max(max(meta['observation_covariance_eigenvalues'])*1e-8,1e-12))

    def test_no_dataset_or_GT_access_during_prediction(self):
        # Imports are complete before this guard: no file or np.load access is
        # permitted at all while the prediction function runs.
        with (mock.patch('builtins.open',side_effect=AssertionError('No files during KDE prediction')),
              mock.patch('numpy.load',side_effect=AssertionError('No GT/arrays during prediction'))):
            xyz=self.adapter.complete(self.points,seed=2)
        self.assertTrue(np.isfinite(xyz).all())
        self.assertFalse(self.kde.last_metadata['GT_used'])

    def test_invalid_inputs_fail_instead_of_fabricating(self):
        for p,m in [(self.points.astype(np.float64),None),(self.points,np.zeros(128,bool)),(self.points,np.ones(128,np.int32)),(np.full((4,3),np.nan,np.float32),None)]:
            with self.assertRaises(ValueError):self.adapter.complete(p,m,seed=1)

    def test_stable_seed_and_export_shared_evaluator_roundtrip(self):
        obj=development_manifest()['object_ids'][0]
        payload=json.dumps([2026,'val',obj,0],separators=(',',':')).encode()
        seed=int.from_bytes(hashlib.sha256(payload).digest()[:4],'little')
        self.assertEqual(seed,stable_object_seed(2026,obj,0))
        xyz=self.adapter.complete(self.points,seed=seed)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=export_prediction(root/'predictions',xyz,model_name='kde',model_version='test',training_seed=None,inference_seed=2026,object_id=obj,reproducibility=self.kde.last_metadata)
            loaded,meta=load_prediction(path);np.testing.assert_array_equal(xyz,loaded)
            self.assertIsNone(meta['model']['training_seed']);self.assertEqual(meta['model']['name'],'kde')
            fake=SimpleNamespace(val_ids=[obj],ground_truth=lambda split,object_id:xyz)
            with mock.patch('team_completion.evaluation.load_development_data',return_value=fake):
                result=evaluate(root/'predictions',root/'unused',root/'evaluation',require_full=False)
            self.assertEqual(result[0]['chamfer_l1'],0);self.assertEqual(result[0]['n_objects'],1)

if __name__=='__main__':unittest.main()
