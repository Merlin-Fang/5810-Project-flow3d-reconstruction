"""E2 reference/target construction tests; synthetic fixtures, no official test data."""

import unittest
import numpy as np
from types import SimpleNamespace
from src.flow3d.data.patch_sampling import fps_indices,reference_metadata,match_anchors
from scripts.e2_prepare import locality


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points=np.random.default_rng(10).uniform(-.5,.5,(16384,3)).astype(np.float32)

    def test_references_are_order_invariant_and_matching_is_bijective(self):
        refs=fps_indices(self.points)
        order=np.random.default_rng(1).permutation(len(self.points))
        other=fps_indices(self.points[order])
        np.testing.assert_array_equal(self.points[refs],self.points[order][other])
        target=self.points[refs]
        permutation=match_anchors(target[::-1],target)
        np.testing.assert_array_equal(target[permutation],target[::-1])
        np.testing.assert_array_equal(np.sort(permutation),np.arange(64))

    def test_targets_are_distinct_local_actual_rows_and_stochastic_coverage_is_measured(self):
        refs,neighbors,stats=reference_metadata(self.points,768)
        self.assertEqual(neighbors.shape[0],64)
        self.assertGreaterEqual(neighbors.shape[1],768)
        self.assertEqual(neighbors.dtype,np.uint16)
        rng=np.random.default_rng(2)
        for region in range(64):
            valid=neighbors[region,:stats['candidate_counts'][region]]
            idx=rng.choice(valid,256,replace=False)
            self.assertEqual(len(np.unique(idx)),256)
            local=self.points[idx]
            self.assertEqual(local.shape,(256,3))
            bound=stats['candidate_radius_per_region'][region]
            self.assertLessEqual(np.linalg.norm(local-self.points[refs[region]],axis=1).max(),bound+1e-6)
        self.assertEqual(len(np.unique(neighbors)),16384)
        a=locality(self.points,refs,neighbors,draws=64,seed=10,counts=stats['candidate_counts'])
        b=locality(self.points,refs,neighbors,draws=64,seed=10,counts=stats['candidate_counts'])
        self.assertEqual(a,b)
        self.assertGreater(a['coverage_by_draws']['64'],a['coverage_by_draws']['1'])
        self.assertGreater(a['mean_within_update_overlap_fraction'],0)
        self.assertLess(a['compactness_ratio_to_random'],.5)

    def test_query_association_and_stateless_resume_sampling(self):
        from src.flow3d.data.patch_sampling import PatchTrainingData
        refs,neighbors,stats=reference_metadata(self.points,768)
        data=object.__new__(PatchTrainingData)
        data.config=SimpleNamespace(patch_selection_seed=20001,neighbor_sampling_seed=20002,
                                    patch=SimpleNamespace(patches_per_cloud=8))
        data.cache=SimpleNamespace(get=lambda *args:(refs,neighbors,stats))
        data.pair_rows={('fixture',0):0};data.assignments=np.arange(64,dtype=np.uint8)[None,::-1]
        batch=SimpleNamespace(object_ids=('fixture',),views=(0,),targets=self.points[None])
        a,q=data.sample(batch,epoch=2,batch_index=30)
        b,r=data.sample(batch,epoch=2,batch_index=30)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(q,r)
        changed,_=data.sample(batch,epoch=2,batch_index=31)
        self.assertFalse(np.array_equal(a,changed))
        for patch,query in zip(a[0],q[0]):
            region=data.assignments[0,query]
            valid=neighbors[region,:stats['candidate_counts'][region]]
            allowed={tuple(x) for x in self.points[valid]}
            self.assertEqual(len({tuple(x) for x in patch}),256)
            self.assertTrue(all(tuple(x) in allowed for x in patch))


if __name__=='__main__':unittest.main()
