"""Behavioral E1 checks on synthetic fixtures; official test data is never opened."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from models import build_model, sample
from src.flow3d.evaluation.evaluate import evaluation_key
from src.flow3d.training.trainer import make_optimizer, train_step
from configs.car_fm_e1_set_pool import get_config as pool_config
from configs.car_fm_e1_slice_attention import get_config as slice_config


def tiny(factory):
    c = factory()
    c.embedding_dim = c.encoder.hidden_dim = c.decoder.hidden_dim = 8
    c.encoder.num_layers = c.decoder.num_layers = 1
    c.encoder.num_heads = c.decoder.num_heads = 2
    c.encoder.num_slices = 4
    if c.model_name == "set_pool_fm":
        c.decoder.pool_dim = 8
    else:
        c.decoder.interaction_slices = 4
    c.use_wandb = False
    c.num_integration_steps = 2
    return c


class E1Tests(unittest.TestCase):
    def test_matched_protocol_and_unchanged_encoder_initialization(self):
        a, b = pool_config(), slice_config()
        for field in ("batch_size", "seed", "num_steps", "num_epochs", "learning_rate", "warmup_steps",
                      "eval_n_clouds", "eval_seed", "num_integration_steps", "coupling", "data_splits"):
            self.assertEqual(a[field], b[field], field)
        self.assertEqual(a.num_steps, 60000)
        self.assertIsNone(a.target_run_minutes)
        self.assertEqual(a.data_splits, ("train", "val"))
        for factory in (pool_config, slice_config):
            c = tiny(factory)
            model = build_model(c)
            from models.ca_enc_fm import build_model as vanilla
            reference = vanilla(c)
            for x, y in zip(jax.tree.leaves(nnx.state(model.encoder)), jax.tree.leaves(nnx.state(reference.encoder))):
                np.testing.assert_array_equal(x, y)
            for name in ("input_proj", "time_embedding", "blocks", "out_norm", "out"):
                for x, y in zip(jax.tree.leaves(nnx.state(getattr(model.decoder, name))),
                                jax.tree.leaves(nnx.state(getattr(reference.decoder, name)))):
                    np.testing.assert_array_equal(x, y)

    def test_shared_time_gaussian_identity_coupling_and_exact_loss(self):
        for factory in (pool_config, slice_config):
            c = tiny(factory)
            model, oracle = build_model(c), build_model(c)
            target = jnp.asarray(np.random.default_rng(7).normal(size=(2, 16384, 3)), dtype=jnp.float32)
            oracle.rngs.noise()
            expected_noise = jax.random.normal(oracle.rngs.noise(), target.shape)
            source, paired, t, x, v = model.training_path(target)
            np.testing.assert_array_equal(source, expected_noise)
            np.testing.assert_array_equal(paired, target)
            np.testing.assert_array_equal(t, jnp.broadcast_to(t[:, :1], t.shape))
            self.assertNotEqual(float(t[0, 0]), float(t[1, 0]))
            self.assertLess(abs(float(source.mean())), .02)
            self.assertLess(abs(float(source.std()) - 1), .02)
            np.testing.assert_allclose(x, (1-t[..., None])*source + t[..., None]*target)
            np.testing.assert_array_equal(v, target-source)
            # Directly verify the production loss against the same sampled path.
            model, oracle = build_model(c), build_model(c)
            obs = jnp.ones((2, 3, 3)); target = target[:, :17]
            _, _, t, x, v = oracle.training_path(target)
            expected = jnp.mean((oracle.decoder(x, t, oracle.encoder(obs)) - v)**2)
            np.testing.assert_allclose(model(obs, target), expected, rtol=1e-6)

    def test_equivariance_batch_independence_masks_and_other_point_influence(self):
        rng = np.random.default_rng(20)
        for factory in (pool_config, slice_config):
            model = build_model(tiny(factory))
            x = jnp.asarray(rng.normal(size=(2, 17, 3)), dtype=jnp.float32)
            t = jnp.full((2, 17), .4); tokens = jnp.asarray(rng.normal(size=(2, 4, 8)), dtype=jnp.float32)
            output = model.decoder(x, t, tokens)
            perm = rng.permutation(17)
            np.testing.assert_allclose(model.decoder(x[:, perm], t[:, perm], tokens), output[:, perm], atol=3e-6)
            np.testing.assert_allclose(model.decoder(x[:1], t[:1], tokens[:1]), output[:1], atol=3e-6)
            changed = x.at[:, 1:, :].add(jnp.array([2., -1., .7]))
            delta = np.linalg.norm(np.asarray(model.decoder(changed, t, tokens)[:, 0] - output[:, 0]))
            self.assertGreater(delta, 1e-5)
            baseline = model.decoder(x, t, tokens, interaction_enabled=False)
            self.assertGreater(float(jnp.linalg.norm(output-baseline)), 1e-5)
            mask = jnp.ones((2, 17), dtype=bool)
            extended = jnp.concatenate((x, jnp.full((2, 5, 3), 1234)), axis=1)
            extended_t = jnp.full((2, 22), .4)
            extended_mask = jnp.pad(mask, ((0, 0), (0, 5)))
            np.testing.assert_allclose(model.decoder(extended, extended_t, tokens, generated_mask=extended_mask)[:, :17], output, atol=3e-6)
            obs = x[:, :3]; reference = model.encoder(obs)
            padded = jnp.pad(obs, ((0, 0), (0, 4), (0, 0)), constant_values=999)
            np.testing.assert_allclose(model.encoder(padded, mask=jnp.array([[1,1,1,0,0,0,0]]*2, dtype=bool)), reference, atol=3e-6)

    def test_interaction_gradients_and_real_update(self):
        for factory in (pool_config, slice_config):
            c = tiny(factory); model = build_model(c); optimizer, _ = make_optimizer(model, c)
            rng = np.random.default_rng(10)
            obs, target = [jnp.asarray(rng.normal(size=shape), dtype=jnp.float32)
                           for shape in ((2, 7, 3), (2, 31, 3))]
            loss, grad = nnx.value_and_grad(lambda m: m(obs, target))(model)
            leaves = jax.tree.leaves(grad['decoder']['interaction'])
            self.assertTrue(all(np.isfinite(x).all() for x in leaves))
            self.assertGreater(float(jnp.sqrt(sum(jnp.sum(x*x) for x in leaves))), 1e-6)
            names = ('phi1','phi2','fusion') if c.model_name=='set_pool_fm' else ('slice_proj','attn','ffn1','ffn2')
            for name in names:
                component = jax.tree.leaves(grad['decoder']['interaction'][name])
                self.assertGreater(float(jnp.sqrt(sum(jnp.sum(x*x) for x in component))), 1e-8,name)
            before = [np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(model.decoder.interaction, nnx.Param))]
            # First LR is zero; the second real optimizer step must change parameters.
            for _ in range(2):
                result = train_step(model, optimizer, obs, jnp.ones((2, 7), dtype=bool), target)
                self.assertTrue(bool(result[2]))
            self.assertEqual(int(optimizer.step[...]), 2)
            after = jax.tree.leaves(nnx.state(model.decoder.interaction, nnx.Param))
            self.assertTrue(any(not np.array_equal(a, b) for a,b in zip(before, after)))

    def test_object_seeds_are_subset_order_independent(self):
        c = pool_config()
        np.testing.assert_array_equal(jax.random.key_data(evaluation_key(c, 'a', 0)),
                                      jax.random.key_data(evaluation_key(c, 'a', 99)))
        self.assertFalse(np.array_equal(jax.random.key_data(evaluation_key(c,'a',0)),
                                       jax.random.key_data(evaluation_key(c,'b',0))))

    def test_explicit_dataset_selection_never_opens_unselected_split(self):
        from data_processing.dataset import PointCloudDataset
        from data_processing.prepare import PROTOCOL, SCHEMA_VERSION, sha256_file
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); hashes = {}
            for split, views in [('train',8), ('val',1)]:
                obj = '02958343/' + split
                (p/f'{split}_ids.json').write_text(json.dumps([obj]))
                (p/f'{split}_pairs.json').write_text(json.dumps([dict(object_id=obj,view=v) for v in range(views)]))
                for name, arr in [('complete',np.zeros((1,16384,3),np.float32)),
                                  ('partial',np.zeros((views*2,3),np.float32)),
                                  ('offsets',np.arange(views+1,dtype=np.int64)*2)]:
                    np.save(p/f'{split}_{name}.npy',arr)
                for f in p.glob(f'{split}_*'): hashes[f.name] = sha256_file(f)
            hashes['test_complete.npy'] = 'must_not_open'
            manifest = dict(schema_version=SCHEMA_VERSION, protocol=PROTOCOL, coordinates='as_released',
                            observation_source='released_partial_pcd',point_selection='none',n_gt_points=16384,
                            counts=dict(train=1,val=1),pair_counts=dict(train=8,val=1),prepared_files=hashes,
                            fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
            (p/'manifest.json').write_text(json.dumps(manifest))
            original = np.load
            def guarded(path,*args,**kwargs):
                self.assertFalse(Path(path).name.startswith('test_'))
                return original(path,*args,**kwargs)
            with mock.patch('numpy.load',side_effect=guarded):
                dataset = PointCloudDataset(p,splits=('train','val'),verify=True)
            self.assertEqual(set(dataset.ids), {'train','val'})
            self.assertEqual(dataset.test_ids, ())
            self.assertEqual(dataset.batch('train',[(dataset.train_ids[0],7)]).targets.shape,(1,16384,3))


if __name__ == '__main__':
    unittest.main()
