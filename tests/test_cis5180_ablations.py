"""Lightweight compatibility and statistical checks; GPU checks live in preflight."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.cis5180_ablations.outputs import export,load
from experiments.cis5180_ablations.metrics import paired,proportions
from team_completion.artifacts import development_manifest


class Contracts(unittest.TestCase):
    def test_deterministic_record_has_no_invented_seed(self):
        xyz=np.zeros((16384,3),np.float32)
        with tempfile.TemporaryDirectory() as root:
            path=export(root,xyz,model_name='det_pcn16k',training_seed=0,
                object_id=development_manifest()['object_ids'][0],checkpoint=dict(id='det0',sha256='a'*64))
            decoded,meta=load(path)
            np.testing.assert_array_equal(decoded,xyz)
            self.assertIsNone(meta['inference']['seed'])
            self.assertIn('infer_deterministic',str(path))
            self.assertTrue(meta['inference']['reproducibility']['deterministic'])
            with self.assertRaises(FileExistsError):
                export(root,xyz,model_name='det_pcn16k',training_seed=0,object_id=meta['object_id'],checkpoint=meta['checkpoint'])

    def test_stochastic_record_keeps_shared_v1(self):
        xyz=np.zeros((16384,3),np.float32)
        with tempfile.TemporaryDirectory() as root:
            path=export(root,xyz,model_name='cvae16k',training_seed=0,inference_seed=2026,
                object_id=development_manifest()['object_ids'][0],checkpoint=dict(id='cvae0',sha256='b'*64))
            decoded,meta=load(path)
            self.assertEqual(meta['schema'],'pcn_completion_prediction_v1')
            self.assertEqual(meta['inference']['seed'],2026)

    def test_paired_bootstrap_and_axis_convention(self):
        result=paired(np.full(100,.01))
        np.testing.assert_allclose(result['bootstrap_CI95'],[.01,.01])
        x=np.array([[0,0,0],[10,2,4]],np.float32)
        p=proportions(x)
        self.assertEqual(p['bbox_length'],10)
        self.assertEqual(p['bbox_height'],2)
        self.assertEqual(p['bbox_width'],4)


if __name__=='__main__':unittest.main()
