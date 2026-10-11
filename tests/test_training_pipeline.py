"""CPU checks of wiring/serialization; never run a training update."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import json
import time

import jax
import numpy as np
from flax import nnx

from configs.car_fm_pipeline_test import get_config
from data_processing.batching import batch_to_model_arrays
from data_processing.dataset import Batch, Example
from models import build_model, sample
from scripts.main import prepare_config
from src.flow3d.evaluation.evaluate import encode
from src.flow3d.evaluation.metrics import chamfer_distance
from src.flow3d.evaluation.rendering import save_triptych
from src.flow3d.training.checkpoints import Checkpoints, checkpoint_state
from src.flow3d.training.trainer import (SnapshotSchedule, estimate_total_steps,
                                        make_optimizer, optimizer_transform, train_step)
from src.flow3d.training import trainer


def tiny_config():
    config = get_config()
    config.embedding_dim = config.encoder.hidden_dim = config.decoder.hidden_dim = 8
    config.encoder.num_layers = config.decoder.num_layers = 1
    config.encoder.num_slices = 4
    config.encoder.num_heads = config.decoder.num_heads = 2
    config.num_integration_steps = 2
    config.use_wandb = False  # Unit checks must never connect to external logging.
    return config


class TrainingPipelineTests(unittest.TestCase):
    def test_padding_preserves_all_points_order_and_targets(self):
        scan_a = np.array([[7, -3, 2], [0, 0, 0]], dtype=np.float32)
        scan_b = np.array([[5, 9, -1]], dtype=np.float32)
        targets = np.arange(2 * 16384 * 3, dtype=np.float32).reshape(2, 16384, 3)
        batch = Batch(np.concatenate((scan_a, scan_b))[None], np.array([2, 1], dtype=np.int32),
                      targets, ("a", "b"), (0, 7), ({}, {}))
        observations, mask, actual_targets = batch_to_model_arrays(batch, width=2048)
        np.testing.assert_array_equal(observations[0, mask[0]], scan_a)
        np.testing.assert_array_equal(observations[1, mask[1]], scan_b)
        np.testing.assert_array_equal(mask.sum(axis=1), [2, 1])
        np.testing.assert_array_equal(actual_targets, targets)
        with self.assertRaisesRegex(ValueError, "truncates"):
            batch_to_model_arrays(batch, width=1)

    def test_chamfer_matches_pcn_average_unsquared_convention(self):
        prediction = [[0, 0, 0], [2, 0, 0]]
        target = [[0, 0, 0]]
        metrics = chamfer_distance(prediction, target)
        self.assertEqual(metrics["chamfer_l1"], .5)
        self.assertEqual(metrics["chamfer_l2"], 1)
        self.assertEqual(chamfer_distance(target, target)["chamfer_l1"], 0)
        self.assertEqual(chamfer_distance(target, prediction), {
            "chamfer_l1": .5, "chamfer_l2": 1,
            "prediction_to_target": 0., "target_to_prediction": 1.})

    def test_step_snapshots_reserve_the_final_image(self):
        schedule = SnapshotSchedule(10000)
        self.assertEqual(schedule.milestones, [1, 2500, 5000, 7500, 10000])
        self.assertFalse(schedule.due(0))
        for step in (1, 2500, 5000, 7500):
            self.assertTrue(schedule.due(step))
            schedule.completed += 1
        self.assertFalse(schedule.due(10000))

    def test_runtime_estimate_chooses_work_without_enforcing_a_deadline(self):
        arguments = dict(target_seconds=3600, elapsed_seconds=100, step=100,
                         durations=[.1] * 50, remaining_snapshots=4, snapshot_seconds=5)
        self.assertEqual(estimate_total_steps(**arguments), 34900)
        arguments["elapsed_seconds"] = 7200
        self.assertEqual(estimate_total_steps(**arguments), 105)

    def test_changing_cosine_horizon_preserves_optimizer_state(self):
        config = tiny_config()
        model = build_model(config)
        optimizer, _ = make_optimizer(model, config)
        before = [np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(optimizer))]
        config.num_steps = 34900
        optimizer.tx, schedule = optimizer_transform(config)
        after = jax.tree.leaves(nnx.state(optimizer))
        for original, actual in zip(before, after):
            np.testing.assert_array_equal(original, actual)
        self.assertAlmostEqual(float(schedule(config.warmup_steps)), config.learning_rate, places=7)
        outputs = train_step.eval_shape(
            model, optimizer, jax.ShapeDtypeStruct((1, 2048, 3), np.float32),
            jax.ShapeDtypeStruct((1, 2048), np.bool_),
            jax.ShapeDtypeStruct((1, 16384, 3), np.float32))
        self.assertEqual([x.shape for x in outputs], [(), (), ()])
        self.assertEqual(int(optimizer.step[...]), 0)

    def test_config_rejects_geometry_changes_and_bad_limits(self):
        dataset = SimpleNamespace(
            pairs={"train": [None] * 45416}, val_ids=list(range(100)),
            ids={"train": (), "val": (), "test": ()},
            offsets={split: np.array([0, 2048]) for split in ("train", "val", "test")})
        config = prepare_config(get_config(), dataset)
        self.assertEqual(config.num_steps, 30000)
        self.assertNotIn("max_run_seconds", config)
        self.assertNotIn("finalize_reserve_seconds", config)
        self.assertTrue(config.use_wandb)
        self.assertEqual(config.num_integration_steps, 50)
        for field, value in (("n_target_points", 1024), ("input_pad_width", 1024),
                             ("eval_split", "test"), ("num_steps", 0)):
            bad = get_config()
            bad[field] = value
            with self.assertRaises(ValueError, msg=field):
                prepare_config(bad, dataset)

    def test_full_test_model_training_shapes_without_executing_updates(self):
        config = get_config()

        def construct():
            model = build_model(config)
            optimizer, _ = make_optimizer(model, config)
            return model, optimizer

        # Trace initialization and forward/backward/update shapes only. All state
        # remains abstract: no optimizer step or real training is executed.
        model, optimizer = nnx.eval_shape(construct)
        outputs = train_step.eval_shape(
            model, optimizer,
            jax.ShapeDtypeStruct((4, 2048, 3), np.float32),
            jax.ShapeDtypeStruct((4, 2048), np.bool_),
            jax.ShapeDtypeStruct((4, 16384, 3), np.float32))
        self.assertEqual([x.shape for x in outputs], [(), (), ()])
        self.assertEqual(outputs[2].dtype, np.bool_)
        self.assertEqual(sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param))), 880323)

    def test_masked_encoder_ignores_arbitrary_padding(self):
        model = build_model(tiny_config())
        points = np.array([[[.1, .2, .3], [-.2, .1, 0]]], dtype=np.float32)
        reference = np.asarray(encode(model, points, np.ones((1, 2), dtype=bool)))
        padded = np.concatenate((points, np.full((1, 5, 3), 1234, dtype=np.float32)), axis=1)
        mask = np.array([[True, True, False, False, False, False, False]])
        actual = np.asarray(encode(model, padded, mask))
        np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=2e-6)

    def test_full_output_sampling_is_finite_repeatable_and_saves_triptych(self):
        config = tiny_config()
        model = build_model(config)
        observation = np.array([[.1, .2, .3], [-.2, .1, 0]], dtype=np.float32)
        conditioning = encode(model, observation[None], np.ones((1, 2), dtype=bool))[0]
        before = np.asarray(model.rngs.default.count[...]).copy()
        key = jax.random.key(2026)
        output = np.asarray(sample(model, config, conditioning, key, 16384))
        again = np.asarray(sample(model, config, conditioning, key, 16384))
        self.assertEqual(output.shape, (16384, 3))
        self.assertTrue(np.isfinite(output).all())
        np.testing.assert_array_equal(output, again)
        np.testing.assert_array_equal(model.rngs.default.count[...], before)
        example = Example(observation, np.zeros((16384, 3), dtype=np.float32), "fixture", "val", 0, {})
        with tempfile.TemporaryDirectory() as directory:
            destination = save_triptych(example, output, Path(directory) / "triptych.png", step=0, chamfer=0)
            self.assertTrue(destination.read_bytes().startswith(b"\x89PNG"))

    def test_checkpoint_restores_parameters_optimizer_and_rng_without_training(self):
        config = tiny_config()
        model = build_model(config)
        optimizer, _ = make_optimizer(model, config)
        model.rngs.noise()  # Exercise a non-initial RNG count without training.
        state = checkpoint_state(model, optimizer, step=0, epoch=2, next_batch=3, best_score=.25)
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = Checkpoints(directory, config)
            try:
                checkpoints.save(state, best=True, final=True)
                other_model = build_model(config)
                other_optimizer, _ = make_optimizer(other_model, config)
                target = checkpoint_state(other_model, other_optimizer, step=0, epoch=0, next_batch=0, best_score=1e30)
                restored = checkpoints.restore_latest(target)
                nnx.update(other_model, restored["model"])
                nnx.update(other_optimizer, restored["optimizer"])
                self.assertEqual(restored["next_batch"], 3)
                self.assertEqual(restored["epoch"], 2)
                self.assertEqual(restored["best_score"], .25)
                for original, actual in zip(jax.tree.leaves(nnx.state(model, nnx.Param)),
                                            jax.tree.leaves(nnx.state(other_model, nnx.Param))):
                    np.testing.assert_array_equal(original, actual)
                np.testing.assert_array_equal(jax.random.key_data(model.rngs.noise()),
                                              jax.random.key_data(other_model.rngs.noise()))
                self.assertEqual(int(other_optimizer.step[...]), 0)
            finally:
                checkpoints.close()

    def test_run_control_flow_with_mocked_updates_saves_five_local_snapshots(self):
        """Exercise orchestration only: the train step and generation are mocked."""
        config = tiny_config()
        config.num_steps = 8
        config.warmup_steps = 1
        config.eval_n_clouds = 1
        observation = np.array([[.1, .2, .3], [-.2, .1, 0]], dtype=np.float32)
        target = np.zeros((16384, 3), dtype=np.float32)
        batch = Batch(observation[None], np.array([2], dtype=np.int32), target[None], ("fixture",), (0,), ({},))
        example = Example(observation, target, "fixture", "val", 0, {})
        dataset = SimpleNamespace(
            val_ids=("fixture",), manifest={"fingerprint": "unit_fixture"},
            iter_epoch=lambda *args, **kwargs: iter([batch] * 8),
            example=lambda *args, **kwargs: example)
        metrics = {"chamfer_l1": .25, "n_clouds": 1}
        records = [{"object_id": "fixture", "chamfer_l1": .25}]
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(trainer.jax, "default_backend", return_value="gpu"), \
                mock.patch.object(trainer, "train_step", return_value=(1., .5, True)) as updates, \
                mock.patch.object(trainer, "evaluate_validation", return_value=(metrics, records, target)), \
                mock.patch.object(trainer, "snapshot_code"):
            # JAX_PLATFORMS=cpu; the GPU check is mocked and no real training or GPU runs.
            # Even if two hours have elapsed, the job completes its planned steps.
            run_dir = trainer.run(config, dataset, runs_root=directory,
                                  started_at=time.monotonic() - 7200)
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["step"], 8)
            self.assertEqual(summary["stop_reason"], "step_limit")
            self.assertEqual(summary["visualizations"], 5)
            self.assertEqual(updates.call_count, 8)
            self.assertEqual(len(list((run_dir / "images").glob("*.png"))), 5)
            events = [json.loads(line) for line in (run_dir / "logs" / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([event["step"] for event in events if event["event"] == "validation"], [1, 2, 4, 6, 8])
            checkpoints = Checkpoints(run_dir, config)
            try:
                model = build_model(config)
                optimizer, _ = make_optimizer(model, config)
                restored = checkpoints.restore_latest(checkpoint_state(
                    model, optimizer, step=0, epoch=0, next_batch=0, best_score=1e30))
                # The mocked loop never applied an optimizer update.
                self.assertEqual(int(restored["optimizer"]["step"][...]), 0)
                self.assertEqual(restored["next_batch"], 8)
            finally:
                checkpoints.close()
            resumed = trainer.run(config, dataset, runs_root=directory, resume_dir=run_dir)
            self.assertEqual(resumed, run_dir)
            self.assertEqual(updates.call_count, 8)
            self.assertEqual(len(list((run_dir / "images").glob("*.png"))), 5)


if __name__ == "__main__":
    unittest.main()
