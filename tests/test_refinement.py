"""CPU-only refinement checks; no optimizer update or training process runs."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from configs.car_fm_refinement import get_config
from models import build_model
from models.ca_enc_fm import build_model as build_stage_one
from models.refinement_fm import interpolation, sample_from_source
from src.flow3d.refinement.cache import RefinementCache, generation_seed
from src.flow3d.refinement.matching import match_points, validate_permutation
from src.flow3d.refinement.stage_one import freeze_model
from src.flow3d.training.logging import MetricsLog
from src.flow3d.training.trainer import make_optimizer, train_step


def tiny_config():
    config = get_config()
    config.embedding_dim = config.encoder.hidden_dim = config.decoder.hidden_dim = 8
    config.encoder.num_layers = config.decoder.num_layers = 1
    config.encoder.num_slices = 4
    config.encoder.num_heads = config.decoder.num_heads = 2
    config.num_integration_steps = 2
    config.use_wandb = False
    return config


def state_arrays(model):
    return [np.asarray(jax.random.key_data(x) if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
                       else x).copy() for x in jax.tree.leaves(nnx.state(model))]


class RefinementTests(unittest.TestCase):
    def test_all_model_configs_use_fifty_steps_and_wandb(self):
        for name in ("base", "car_fm_capacity_baseline", "car_fm_pipeline_test", "car_fm_small",
                     "car_fm_main", "car_fm_more_tokens", "car_fm_wider", "debug_car", "car_fm_refinement"):
            config = importlib.import_module(f"configs.{name}").get_config()
            self.assertEqual(config.num_integration_steps, 50, name)
            self.assertTrue(config.use_wandb, name)
        self.assertEqual(get_config().stage_one.num_integration_steps, 50)

    def test_permutation_rejects_incomplete_duplicates_and_invalid_indices(self):
        for values in ([0, 0, 2], [0, 1], [-1, 1, 2], [0, 1, 3], [0., 1., 2.]):
            with self.assertRaises(ValueError):
                validate_permutation(values, 3)
        validate_permutation(np.array([2, 0, 1]), 3)

    def test_sparse_matching_zero_cost_and_conflicts_with_residual_repair(self):
        settings = dict(method="sparse_candidates_v2", initial_candidates=1,
                        max_candidates=2, residual_exact_limit=2)
        target = np.arange(30).reshape(10, 3).astype(float)
        source = target[::-1].copy()
        permutation, stats = match_points(source, target, settings)
        np.testing.assert_array_equal(target[permutation], source)
        self.assertEqual(stats["mean_squared_cost"], 0)
        # Every source's initial candidates are the same two targets; repair is
        # forced and must consume each of the remaining targets exactly once.
        permutation, stats = match_points(np.zeros((10, 3)), target, settings)
        validate_permutation(permutation, 10)
        self.assertGreater(stats["repair_fraction"], 0)
        self.assertTrue(np.isfinite(stats["mean_squared_cost"]))
        with self.assertRaises(ValueError):
            match_points(source[:-1], target, settings)

    def test_interpolation_endpoints_velocity_and_dimensions(self):
        source = jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3)
        target = source * .5 + 2
        for time, expected in ((0., source), (1., target)):
            x, velocity = interpolation(source, target, jnp.full((2, 4), time))
            np.testing.assert_array_equal(x, expected)
            np.testing.assert_array_equal(velocity, target - source)
        with self.assertRaises(ValueError):
            interpolation(source, target[:, :-1], jnp.zeros((2, 4)))
        with self.assertRaises(ValueError):
            interpolation(source, target, jnp.zeros((2,)))

    def test_stage_one_freezing_and_stage_two_independence(self):
        config = tiny_config()
        stage_one = build_stage_one(config)
        original = [np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(stage_one, nnx.Param))]
        frozen = freeze_model(stage_one)
        self.assertEqual(jax.tree.leaves(nnx.state(frozen, nnx.Param)), [])
        refinement = build_model(config)
        self.assertTrue(jax.tree.leaves(nnx.state(refinement.encoder, nnx.Param)))
        self.assertTrue(jax.tree.leaves(nnx.state(refinement.decoder, nnx.Param)))
        for before, after in zip(original, jax.tree.leaves(nnx.state(refinement, nnx.Param))):
            np.testing.assert_array_equal(before, after)  # normal initialization, same seed
        from src.flow3d.evaluation.evaluate import encode
        observations = jnp.zeros((1, 4, 3))
        mask = jnp.ones((1, 4), dtype=bool)
        state_before = state_arrays(frozen)
        tokens = encode(frozen, observations, mask)[0]
        from models.ca_enc_fm import sample
        prediction = sample(frozen, config, tokens, jax.random.key(1), 8)
        self.assertTrue(np.isfinite(prediction).all())
        for before, after in zip(state_before, state_arrays(frozen)):
            np.testing.assert_array_equal(before, after)
        # Parameter objects are independent even though normal initialization
        # with the same configured seed produces the same initial arrays.
        kernel_before = np.asarray(frozen.encoder.input_proj.kernel[...]).copy()
        refinement.encoder.input_proj.kernel[...] += 1
        np.testing.assert_array_equal(frozen.encoder.input_proj.kernel[...], kernel_before)

    def test_full_size_refinement_update_shapes_are_only_traced(self):
        config = get_config()
        def construct():
            model = build_model(config)
            return model, make_optimizer(model, config)[0]

        model, optimizer = nnx.eval_shape(construct)
        outputs = train_step.eval_shape(
            model, optimizer, jax.ShapeDtypeStruct((4, 2048, 3), np.float32),
            jax.ShapeDtypeStruct((4, 2048), np.bool_),
            jax.ShapeDtypeStruct((4, 16384, 3), np.float32),
            jax.ShapeDtypeStruct((4, 16384, 3), np.float32))
        self.assertEqual([x.shape for x in outputs], [(), (), ()])
        self.assertEqual(sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param))), 880323)

    def test_refinement_sampler_starts_at_source_and_resets_time(self):
        config = tiny_config()
        model = build_model(config)
        for _, variable in nnx.iter_graph(model.decoder):
            if isinstance(variable, nnx.Param):
                variable[...] = jnp.zeros_like(variable[...])
        model.decoder.out.bias[...] = jnp.array([1., 2., 3.])
        source = jnp.zeros((8, 3))
        result = sample_from_source(model, config, jnp.zeros((4, 8)), source)
        np.testing.assert_array_equal(result, np.tile([1., 2., 3.], (8, 1)))

    def test_cache_round_trip_corruption_rejection_and_atomic_completion(self):
        config = tiny_config()
        config.n_target_points = 8
        dataset = SimpleNamespace(manifest={"fingerprint": "fixture"},
                                  pairs={"train": [{"object_id": "car", "view": 0}]})
        with tempfile.TemporaryDirectory() as temporary:
            config.refinement_cache.root = temporary
            cache = RefinementCache(config, dataset, {"step": 58608}, create=True)
            source = np.zeros((8, 3), dtype=np.float32)
            permutation = np.arange(8, dtype=np.int32)
            statistics = {"valid_permutation": True, "repair_fraction": 0.}
            with self.assertRaises(ValueError):
                cache.require_complete()
            cache.save("train", "car", 0, 0, source, permutation, statistics)
            actual, pi, stats = cache.load("train", "car", 0)
            np.testing.assert_array_equal(actual, source)
            np.testing.assert_array_equal(pi, permutation)
            cache.mark_complete()
            cache.require_complete()
            self.assertFalse(list(cache.path.rglob("*.tmp")))
            self.assertNotEqual(generation_seed(config, "train", "car", 0), generation_seed(config, "val", "car", 0))
            self.assertNotEqual(generation_seed(config, "train", "car", 0), generation_seed(config, "train", "car", 0, 1))
            cache.entry_path("train", "car", 0).write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "rejecting"):
                cache.load("train", "car", 0)
            with self.assertRaises(ValueError):
                cache.require_complete()
            config.matching.max_candidates *= 2
            other = RefinementCache(config, dataset, {"step": 58608}, create=True)
            self.assertNotEqual(cache.path, other.path)

    def test_wandb_logging_and_resume_id_with_mocked_external_service(self):
        config = get_config()
        wandb = mock.MagicMock()
        wandb.util.generate_id.return_value = "unit_run"
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict("sys.modules", {"wandb": wandb}):
            log = MetricsLog(directory, config)
            log.write({"event": "validation", "step": 2, "metrics": {"chamfer_l1": .25},
                       "image": "images/progress.png"})
            log.close()
            self.assertEqual(wandb.init.call_args.kwargs["project"], "flow3d-car")
            payload = wandb.init.return_value.log.call_args.args[0]
            self.assertEqual(payload["validation/chamfer_l1"], .25)
            self.assertNotIn("validation/progress", payload)
            wandb.Image.assert_not_called()
            self.assertEqual(json.loads(log.path.read_text())["image"], "images/progress.png")
            log = MetricsLog(directory, config, resume=True)
            self.assertEqual(wandb.init.call_args.kwargs["id"], "unit_run")
            log.close()

    def test_cached_batches_reorder_targets_and_resume_without_changing_dataset(self):
        from data_processing.dataset import Batch
        config = tiny_config()
        config.input_pad_width = 4
        target = np.arange(16384 * 3, dtype=np.float32).reshape(16384, 3) / 100000
        partial = np.zeros((3, 3), dtype=np.float32)

        def batch(split, pairs):
            return Batch(np.concatenate([partial for _ in pairs])[None],
                         np.full(len(pairs), 3, dtype=np.int32),
                         np.stack([target for _ in pairs]),
                         tuple(obj for obj, _ in pairs), tuple(view for _, view in pairs),
                         tuple({} for _ in pairs))

        dataset = SimpleNamespace(manifest={"fingerprint": "fixture"}, train_seed=0,
                                  pairs={"train": [{"object_id": "a", "view": 0},
                                                   {"object_id": "b", "view": 0}]}, batch=batch)
        permutation = np.arange(16384, dtype=np.int32)[::-1]
        with tempfile.TemporaryDirectory() as temporary:
            config.refinement_cache.root = temporary
            cache = RefinementCache(config, dataset, {"step": 58608}, create=True)
            for index, obj in enumerate(("a", "b")):
                cache.save("train", obj, 0, 0, np.full_like(target, index), permutation,
                           {"valid_permutation": True})
            entries = list(cache.iter_epoch(0, batch_size=1))
            resumed = list(cache.iter_epoch(0, batch_size=1, start_batch=1))
            self.assertEqual(resumed[0][0].object_ids, entries[1][0].object_ids)
            for original, actual in zip(entries[1][1], resumed[0][1]):
                np.testing.assert_array_equal(original, actual)
            for native_batch, (_, mask, reordered, source) in entries:
                np.testing.assert_array_equal(reordered[0], target[permutation])
                np.testing.assert_array_equal(native_batch.targets[0], target)
                self.assertEqual(int(mask.sum()), 3)
                expected_source = 0 if native_batch.object_ids[0] == "a" else 1
                np.testing.assert_array_equal(source[0], np.full_like(target, expected_source))

    def test_cascade_inference_runs_both_stages_from_the_same_source(self):
        from ml_collections import ConfigDict
        from src.flow3d.refinement.evaluate import sample_cascade
        config = tiny_config()
        config.n_target_points = 8
        stage_config = ConfigDict(config.to_dict())
        stage_config.model_name = "ca_enc_fm"
        stage_config.coupling = "independent"
        stage_one = build_stage_one(stage_config)
        refinement = build_model(config)
        for model in (stage_one, refinement):
            for _, variable in nnx.iter_graph(model.decoder):
                if isinstance(variable, nnx.Param):
                    variable[...] = jnp.zeros_like(variable[...])
        refinement.decoder.out.bias[...] = jnp.ones(3)
        freeze_model(stage_one)
        source, refined, timing = sample_cascade(
            stage_one, stage_config, refinement, config,
            jnp.zeros((1, 4, 3)), jnp.ones((1, 4), dtype=bool), jax.random.key(1))
        np.testing.assert_allclose(refined, source + 1, atol=2e-7)
        self.assertGreater(timing["cascade_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
