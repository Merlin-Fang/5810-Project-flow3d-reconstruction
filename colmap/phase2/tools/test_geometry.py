"""File-format and real candidate integration checks; no neural/GPU execution."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from geometry import read_array,write_ply,read_ply
from inspect_dense import mask_for
from prepare_partial import fps

ROOT=Path(__file__).resolve().parents[1]


class GeometryTests(unittest.TestCase):
    def test_colmap_fortran_depth_layout_and_binary_ply(self):
        with tempfile.TemporaryDirectory(prefix='phase2-geometry-') as tmp:
            p=Path(tmp);expected=np.arange(24,dtype='f4').reshape(3,4,2)
            with (p/'array.bin').open('wb') as f:
                f.write(b'4&3&2&');expected.transpose(1,0,2).ravel(order='F').tofile(f)
            np.testing.assert_array_equal(read_array(p/'array.bin'),expected)
            xyz=np.array([[1,2,3],[-4,5,6]],'f4');rgb=np.array([[10,20,30],[40,50,60]],'u1')
            write_ply(p/'cloud.ply',xyz,rgb);a,b=read_ply(p/'cloud.ply')
            np.testing.assert_array_equal(a,xyz);np.testing.assert_array_equal(b,rgb)

    def test_distortion_free_mask_maps_to_rescaled_camera(self):
        old=dict(model='SIMPLE_RADIAL',width=128,height=96,params=np.array([100,64,48,0.]))
        new=dict(model='PINHOLE',width=64,height=48,params=np.array([50,50,32,24.]))
        mask=mask_for(new,old,[[.25,.25],[.75,.25],[.75,.75],[.25,.75]])
        self.assertTrue(mask[24,32]);self.assertFalse(mask[4,4]);self.assertFalse(mask[24,8])

    def test_released_candidate_and_similarity_transform(self):
        prepared = ROOT / 'partial_moge_7279_review_v2'
        with np.load(prepared / 'model_input.npz', allow_pickle=False) as data:
            partial, mask = data['partial'], data['mask']
        indices = np.load(prepared / 'source_indices.npy', allow_pickle=False)
        transform = np.load(prepared / 'transform.npy', allow_pickle=False)
        inverse = np.load(prepared / 'inverse_transform.npy', allow_pickle=False)

        self.assertEqual(partial.shape, (1, 2048, 3))
        self.assertEqual(partial.dtype, np.dtype('float32'))
        self.assertTrue(np.isfinite(partial).all())
        self.assertEqual(mask.shape, (1, 2048))
        self.assertEqual(mask.dtype, np.dtype('bool'))
        self.assertEqual(int(mask.sum()), 2048)
        self.assertEqual(len(set(indices.tolist())), 2048)
        np.testing.assert_allclose(transform @ inverse, np.eye(4), atol=1e-7)
        scales = np.linalg.svd(transform[:3, :3])[1]
        np.testing.assert_allclose(scales, [scales[0]] * 3, atol=1e-7)
        self.assertGreater(np.linalg.det(transform[:3, :3]), 0)

    def test_candidate_is_exactly_observed_when_archive_is_available(self):
        archived = ROOT / 'moge_single_7279_small/inspection/vehicle_clean.npz'
        if not archived.is_file():
            self.skipTest('requires the archived MoGe foreground cloud')
        prepared = ROOT / 'partial_moge_7279_review_v2'
        with np.load(prepared / 'model_input.npz', allow_pickle=False) as data:
            partial = data['partial'][0]
        with np.load(archived, allow_pickle=False) as cloud:
            original = cloud['xyz']
        indices = np.load(prepared / 'source_indices.npy', allow_pickle=False)
        inverse = np.load(prepared / 'inverse_transform.npy', allow_pickle=False)
        observed = partial @ inverse[:3, :3].T + inverse[:3, 3]
        np.testing.assert_allclose(observed, original[indices], atol=1e-6)

    def test_fps_handles_short_input_without_duplicate_observations(self):
        x=np.random.default_rng(3).normal(size=(19,3));ids=fps(x,2048)
        self.assertEqual(len(ids),19);self.assertEqual(len(set(ids)),19)


if __name__=='__main__':unittest.main()
