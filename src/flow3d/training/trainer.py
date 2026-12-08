"""Single-GPU FM training on the unchanged released PCN pairs."""

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import hashlib
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from data_processing.batching import batch_to_model_arrays
from models import build_model
from src.flow3d.evaluation.evaluate import evaluate_validation, validation_ids
from src.flow3d.evaluation.rendering import save_triptych
from .checkpoints import Checkpoints, checkpoint_state, restore_model_parameters
from .logging import MetricsLog, dependency_versions, write_json


@nnx.jit
def train_step(model, optimizer, observations, mask, targets, sources=None, *, patch_queries=None):
    def objective(m):
        if patch_queries is not None:
            return m(observations, targets, context_mask=mask, patch_queries=patch_queries)
        if sources is None:
            return m(observations, targets, context_mask=mask)
        return m(observations, targets, context_mask=mask, source_points=sources)

    loss, gradients = nnx.value_and_grad(
        objective)(model)
    norm = optax.tree.norm(gradients)
    finite = jnp.isfinite(loss) & jnp.isfinite(norm)

    def update(m, opt, grads):
        opt.update(m, grads)

    def skip(m, opt, grads):
        pass

    nnx.cond(finite, update, skip, model, optimizer, gradients)
    return loss, norm, finite


def optimizer_transform(config):
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=config.learning_rate,
        warmup_steps=config.warmup_steps, decay_steps=config.num_steps,
        end_value=config.end_learning_rate)
    transform = optax.chain(optax.clip_by_global_norm(config.gradient_clip_norm), optax.adam(schedule))
    return transform, schedule


def make_optimizer(model, config):
    transform, schedule = optimizer_transform(config)
    optimizer = nnx.Optimizer(model, transform, wrt=nnx.Param)
    return optimizer, schedule


def estimate_total_steps(*, target_seconds, elapsed_seconds, step, durations,
                         remaining_snapshots, snapshot_seconds):
    """Choose work once from measured throughput; this never stops a running job."""
    seconds_per_update = float(np.median(durations[-50:]))
    if not math.isfinite(seconds_per_update) or seconds_per_update <= 0:
        raise ValueError("cannot estimate runtime from invalid update timings")
    remaining = max(0., target_seconds - elapsed_seconds - remaining_snapshots * snapshot_seconds)
    return max(step + remaining_snapshots + 1, step + round(remaining / seconds_per_update))


@dataclass
class SnapshotSchedule:
    """First update, three progress milestones, then the final trained state."""
    max_steps: int
    count: int = 5
    completed: int = 0

    @property
    def milestones(self):
        return [1] + [math.ceil(self.max_steps * i / (self.count - 1))
                      for i in range(1, self.count)]

    def due(self, step):
        if self.completed >= self.count - 1:
            return False  # Reserve the last image for the actual stopping point.
        return step >= self.milestones[self.completed]


def snapshot_code(run_dir):
    root = Path(__file__).resolve().parents[3]
    for name in ("configs", "models", "scripts", "src", "data_processing"):
        shutil.copytree(root / name, Path(run_dir) / "code" / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "notebooks", "tests"))


def source_provenance():
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for name in ("configs", "models", "scripts", "src", "data_processing")
              for p in sorted((root / name).rglob("*.py"))}
    return {"git_revision": git("rev-parse", "HEAD"),
            "working_tree": git("status", "--porcelain=v1", "--untracked-files=normal"),
            "source_sha256": hashes}


def run(config, dataset, *, runs_root, started_at=None, resume_dir=None):
    started_at = time.monotonic() if started_at is None else started_at
    if jax.default_backend() != "gpu":
        raise RuntimeError("training requires a visible CUDA GPU; check --gpu and the flax-nnx environment")
    refinement = config.model_name == "refinement_fm"
    patch_mode = config.model_name == 'patch_fm'
    patch_data = None
    device_monitor = None
    if patch_mode:
        from src.flow3d.data.patch_sampling import PatchTrainingData
        from models.patch_anchor import resolve_geometry
        resolve_geometry(config)
        patch_data = PatchTrainingData(config,dataset)
    cache = stage_one = stage_config = checkpoint_identity = None
    if refinement:
        from src.flow3d.refinement.cache import RefinementCache
        from src.flow3d.refinement.stage_one import inspect_stage_one, load_stage_one
        _, checkpoint_identity = inspect_stage_one(config, dataset)
        cache = RefinementCache(config, dataset, checkpoint_identity)
        cache.require_complete()
        stage_one, stage_config, checkpoint_identity = load_stage_one(config, dataset)
    if resume_dir is None:
        run_id = f"{config.run_name}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
        run_dir = Path(runs_root).expanduser().resolve() / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(run_dir / "config.json", config.to_dict())
        snapshot_code(run_dir)
    else:
        run_dir = Path(resume_dir).expanduser().resolve()
        run_id = run_dir.name
    val_ids = validation_ids(dataset, config.eval_n_clouds)
    environment = {
        "packages": dependency_versions(), "device": str(jax.devices()[0]),
        "device_kind": jax.devices()[0].device_kind,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data_fingerprint": dataset.manifest["fingerprint"],
        "validation_ids": list(val_ids), "coordinates": "as_released", "point_selection": "none"}
    environment.update(source_provenance())
    if patch_mode:
        environment.update(geometry_checkpoint=config.geometry_checkpoint,
                           geometry_checkpoint_sha256=config.geometry_checkpoint_sha256,
                           patch_cache_identity=patch_data.cache.identity,
                           assignment_cache=config.assignment_cache,
                           source_distribution=config.source_distribution,source_sigma=config.source_sigma)
        import subprocess as _subprocess
        selected_gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
        environment['physical_gpu_identity']=_subprocess.check_output(
            ['nvidia-smi','-i',selected_gpu,'--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],text=True).strip()
    if refinement:
        environment.update(stage_one_checkpoint=checkpoint_identity, cache_path=str(cache.path),
                           cache_identity=cache.identity)
    if resume_dir is None:
        write_json(run_dir / "environment.json", environment)
    else:
        import json
        previous = json.loads((run_dir / "environment.json").read_text())
        for name in ("data_fingerprint", "validation_ids", "cache_identity", "stage_one_checkpoint",
                     'geometry_checkpoint_sha256','patch_cache_identity','assignment_cache'):
            if previous.get(name) != environment.get(name):
                raise ValueError(f"cannot resume with changed {name}")
    log = MetricsLog(run_dir, config, resume=resume_dir is not None)
    checkpoints = None
    step, epoch, next_batch, best_score = 0, 0, 0, 1e30
    cloud_examples_processed = 0
    reason = "step_limit"
    elapsed = lambda: time.monotonic() - started_at
    snapshots = SnapshotSchedule(config.num_steps, config.num_visualizations)
    durations, snapshot_seconds = [], 0.
    model = build_model(config)
    if patch_mode:
        from .device_monitor import DeviceMonitor
        device_monitor=DeviceMonitor(int(os.environ['CUDA_VISIBLE_DEVICES']),run_dir/'gpu_telemetry.jsonl')
    optimizer, learning_rate = make_optimizer(model, config)
    n_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
    print(f"Run directory: {run_dir}", flush=True)
    print(f"GPU selection: {os.environ.get('CUDA_VISIBLE_DEVICES')} ({jax.devices()[0].device_kind}) | parameters: {n_params:,} | step limit: {config.num_steps:,}", flush=True)
    if config.get("target_run_minutes") is not None:
        print(f"Runtime target: approximately {config.target_run_minutes:g} minutes; estimate steps after {config.runtime_estimation_steps} updates", flush=True)
    print(f"Training finishes at the planned step count; W&B {'enabled' if config.use_wandb else 'disabled'}", flush=True)
    write_json(run_dir / "run.json", {"run_id": run_id, "parameters": n_params,
                                      "dataset_fingerprint": dataset.manifest["fingerprint"]})
    if patch_mode:
        write_json(run_dir/'architecture.json',dict(trainable_decoder_parameters=n_params,
                   frozen_geometry_parameters=sum(x.size for x in jax.tree.leaves(nnx.state(model.geometry))),
                   geometry_checkpoint=config.geometry_checkpoint,geometry_checkpoint_sha256=config.geometry_checkpoint_sha256))

    def state():
        result = checkpoint_state(model, optimizer, step=step, epoch=epoch,
                                  next_batch=next_batch, best_score=best_score)
        result["snapshots_completed"] = int(snapshots.completed)
        if patch_mode: result['cloud_examples_processed']=int(cloud_examples_processed)
        return result

    def visualize():
        nonlocal best_score, snapshot_seconds
        snapshot_started_at = time.monotonic()
        if patch_mode:
            from src.flow3d.evaluation.e2 import evaluate_patch_validation
            metrics,records,prediction=evaluate_patch_validation(model,config,dataset,val_ids)
        elif refinement:
            from src.flow3d.refinement.evaluate import evaluate_cascade
            metrics, records, prediction = evaluate_cascade(
                stage_one, stage_config, model, config, dataset, val_ids)
        else:
            metrics, records, prediction = evaluate_validation(model, config, dataset, val_ids)
        index = snapshots.completed + 1
        image_path = run_dir / "images" / f"snapshot_{index:02d}_step_{step:07d}.png"
        example = dataset.example("val", val_ids[0], view=0)
        if refinement:
            from src.flow3d.evaluation.rendering import save_cascade
            save_cascade(example, prediction["stage_one"], prediction["refined"], image_path,
                         step=step, chamfer=records[0]["chamfer_l1"])
            for name, points in prediction.items():
                np.save(image_path.with_name(f"{image_path.stem}_{name}.npy"), points)
        else:
            if config.get("final_e1_evaluation", False) or patch_mode:
                from src.flow3d.evaluation.e1 import geometry_image
                geometry_image(example, prediction, image_path,
                               title=f"{config.experiment_id} | {example.object_id} | step {step} | CD {records[0]['chamfer_l1']:.6f}")
            else:
                save_triptych(example, prediction, image_path, step=step, chamfer=records[0]["chamfer_l1"])
            np.save(run_dir / "images" / f"snapshot_{index:02d}_step_{step:07d}_output.npy", prediction)
        improved = metrics["chamfer_l1"] < best_score
        if improved:
            best_score = metrics["chamfer_l1"]
        log.write({"event": "validation", "step": step, "elapsed_seconds": elapsed(),
                   "snapshot": index, "image": str(image_path.relative_to(run_dir)),
                   "metrics": metrics, "per_cloud": records, "best": improved,
                   "integration_steps": config.num_integration_steps})
        snapshots.completed += 1
        periodic_every = config.get("permanent_every_evals", 0)
        checkpoints.save(state(), best=improved,
                         periodic=bool(periodic_every and snapshots.completed % periodic_every == 0))
        snapshot_seconds = time.monotonic() - snapshot_started_at
        print(f"step {step:,} | validation CD {metrics['chamfer_l1']:.6f} | saved {image_path.name}", flush=True)

    log.write({"event": "start", "elapsed_seconds": elapsed(), "parameters": n_params,
               "data_fingerprint": dataset.manifest["fingerprint"], "wandb": bool(config.use_wandb)})
    try:
        checkpoints = Checkpoints(run_dir, config)
        if resume_dir is not None:
            restored = checkpoints.restore_latest(state())
            nnx.update(model, restored["model"])
            nnx.update(optimizer, restored["optimizer"])
            step, epoch, next_batch = (int(restored[name]) for name in ("step", "epoch", "next_batch"))
            best_score = float(restored["best_score"])
            if patch_mode: cloud_examples_processed=int(restored['cloud_examples_processed'])
            if "snapshots_completed" in restored:
                snapshots.completed = int(restored["snapshots_completed"])
            else:
                import json
                snapshots.completed = sum(
                    record.get("event") == "validation" and record.get("step", 0) <= step
                    for record in (json.loads(line) for line in log.path.read_text().splitlines()))
            log.write({"event": "resume", "step": step, "epoch": epoch, "next_batch": next_batch})
        previous_update_finished_at = time.monotonic()
        try:
            while epoch < config.num_epochs and step < config.num_steps:
                batches = (patch_data.iter_epoch(epoch,batch_size=config.batch_size,start_batch=next_batch)
                           if patch_mode else cache.iter_epoch(epoch, batch_size=config.batch_size, start_batch=next_batch)
                           if refinement else dataset.iter_epoch(
                               epoch, batch_size=config.batch_size, start_batch=next_batch))
                for batch_index, item in enumerate(
                        batches,
                        start=next_batch):
                    t0 = time.monotonic()
                    if device_monitor is not None:device_monitor.check()
                    if patch_mode:
                        batch,arrays,queries=item
                    elif refinement:
                        batch, arrays = item
                    else:
                        batch = item
                        arrays = batch_to_model_arrays(batch, width=config.input_pad_width)
                    if patch_mode:
                        loss,norm,finite=train_step(model,optimizer,*map(jax.device_put,arrays),patch_queries=jax.device_put(queries))
                    else:
                        loss, norm, finite = train_step(model, optimizer, *map(jax.device_put, arrays))
                    loss, norm, finite = float(loss), float(norm), bool(finite)
                    if not finite:
                        raise FloatingPointError(f"non-finite loss/gradient at update {step + 1}; optimizer update skipped")
                    step += 1
                    if patch_mode: cloud_examples_processed += len(batch.object_ids)
                    next_batch = batch_index + 1
                    seconds = time.monotonic() - t0  # float(loss) synchronizes the GPU.
                    if step > 10:
                        # Include loading the next native batch; exclude initial
                        # compilation and the separate validation/plotting work.
                        durations.append(time.monotonic() - previous_update_finished_at)
                    if step == 1 or step % config.log_every_steps == 0 or step == config.num_steps:
                        extra = (dict(cloud_examples_processed=cloud_examples_processed,
                                      patches_processed=cloud_examples_processed*config.patch.patches_per_cloud,
                                      target_points_processed=cloud_examples_processed*config.patch.patches_per_cloud*config.patch.points_per_patch,
                                      cloud_batch_size=len(batch.object_ids),patches_per_cloud=config.patch.patches_per_cloud,
                                      points_per_patch=config.patch.points_per_patch)
                                 if patch_mode else {})
                        log.write({"event": "train", "step": step, "epoch": epoch,
                                   "next_batch": next_batch, "loss": loss, "gradient_norm": norm,
                                   "learning_rate": float(learning_rate(step - 1)),
                                   "step_seconds": seconds, "elapsed_seconds": elapsed(),
                                   "object_ids": batch.object_ids, "views": batch.views,
                                   "observed_lengths": batch.observation_lengths.tolist(),
                                   "target_points": int(batch.targets.shape[1]),**extra})
                        print(f"step {step:,}/{config.num_steps:,} | loss {loss:.6f} | {seconds:.3f}s/update | {elapsed()/60:.1f} min", flush=True)
                    if (config.get("target_run_minutes") is not None
                            and step == config.runtime_estimation_steps):
                        config.num_steps = estimate_total_steps(
                            target_seconds=config.target_run_minutes * 60,
                            elapsed_seconds=elapsed(), step=step, durations=durations,
                            remaining_snapshots=snapshots.count - snapshots.completed,
                            snapshot_seconds=snapshot_seconds)
                        config.num_epochs = math.ceil(config.num_steps / math.ceil(
                            len(dataset.pairs["train"]) * (config.refinement_cache.seeds_per_observation
                                                          if refinement else 1) / config.batch_size))
                        snapshots.max_steps = config.num_steps
                        # Change the cosine horizon while keeping Adam moments,
                        # optimizer count, model parameters, and RNG state intact.
                        optimizer.tx, learning_rate = optimizer_transform(config)
                        write_json(run_dir / "config.json", config.to_dict())
                        log.update_config(config)
                        log.write({"event": "runtime_estimate", "step": step,
                                   "elapsed_seconds": elapsed(), "planned_steps": config.num_steps,
                                   "planned_epochs": config.num_epochs,
                                   "median_update_seconds": float(np.median(durations[-50:])),
                                   "target_minutes": config.target_run_minutes})
                        print(f"Measured throughput: {np.median(durations[-50:]):.4f}s/update; planned {config.num_steps:,} total updates for roughly {config.target_run_minutes:g} minutes", flush=True)
                    if snapshots.due(step):
                        visualize()
                    previous_update_finished_at = time.monotonic()
                    if step >= config.num_steps:
                        break
                else:
                    epoch += 1
                    next_batch = 0
                    continue
                break
            if epoch >= config.num_epochs and step < config.num_steps:
                reason = "epoch_limit"
        except KeyboardInterrupt:
            reason = "interrupted"
            print("Interrupted; saving the current state.", flush=True)
            checkpoints.save(state(), final=True)
        if reason != "interrupted" and step > 0 and snapshots.completed < snapshots.count:
            visualize()
        checkpoints.save(state(), final=True)
        training_elapsed_seconds = elapsed()
        training_gpu_memory_stats = jax.devices()[0].memory_stats()
        if patch_mode and reason != 'interrupted' and step == config.num_steps:
            selected_step=checkpoints.best.latest_step()
            restore_model_parameters(model,run_dir/'checkpoints/best'/str(selected_step))
            from src.flow3d.evaluation.e2 import evaluate_patch_experiment
            comparison=evaluate_patch_experiment(model,config,dataset,run_dir,selected_step)
            log.write(dict(event='final_validation',step=step,metrics=comparison['metrics']))
        if refinement and reason != "interrupted" and step > 0:
            # Select with the existing fixed validation subset; compare the best
            # selected stage-two state on every official validation object.
            restore_model_parameters(
                model, run_dir / "checkpoints/best" / str(checkpoints.best.latest_step()))
            from src.flow3d.refinement.evaluate import evaluate_cascade
            comparison, records, _ = evaluate_cascade(
                stage_one, stage_config, model, config, dataset, dataset.val_ids)
            write_json(run_dir / "validation_comparison.json", {
                "checkpoint_step": checkpoints.best.latest_step(), "metrics": comparison,
                "per_cloud": records, "stage_one_checkpoint": checkpoint_identity,
                "stage_one_steps": config.stage_one.num_integration_steps,
                "refinement_steps": config.num_integration_steps, "test_evaluated": False})
            log.write({"event": "final_validation", "step": step, "metrics": comparison})
        if config.get("final_e1_evaluation", False) and reason != "interrupted" and step == config.num_steps:
            selected_step = checkpoints.best.latest_step()
            restore_model_parameters(model, run_dir / "checkpoints/best" / str(selected_step))
            from src.flow3d.evaluation.e1 import evaluate_experiment
            comparison = evaluate_experiment(model, config, dataset, run_dir, selected_step)
            log.write({"event": "final_validation", "step": step, "metrics": comparison["metrics"]})
        summary = {"status": "interrupted" if reason == "interrupted" else "finished",
                   "stop_reason": reason, "step": step,
                   "epoch": epoch, "next_batch": next_batch, "elapsed_seconds": elapsed(),
                   "visualizations": snapshots.completed,
                   "best_validation_chamfer_l1": None if best_score == 1e30 else best_score,
                   "validation_clouds": len(val_ids), "test_evaluated": False}
        if config.get("final_e1_evaluation", False) or patch_mode:
            summary.update(selected_checkpoint_step=checkpoints.best.latest_step(),
                           selected_checkpoint_path=str(run_dir / "checkpoints/best" / str(checkpoints.best.latest_step())),
                           training_elapsed_seconds=training_elapsed_seconds,
                           steady_median_update_seconds=float(np.median(durations)) if durations else None,
                           steady_mean_update_seconds=float(np.mean(durations)) if durations else None,
                           training_gpu_memory_stats=training_gpu_memory_stats)
        if patch_mode:
            summary.update(cloud_examples_processed=cloud_examples_processed,
                           patches_processed=cloud_examples_processed*config.patch.patches_per_cloud,
                           target_points_processed=cloud_examples_processed*config.patch.patches_per_cloud*config.patch.points_per_patch,
                           geometry_checkpoint=config.geometry_checkpoint,geometry_checkpoint_sha256=config.geometry_checkpoint_sha256,
                           gpu_monitor=device_monitor.summary())
        write_json(run_dir / "summary.json", summary)
        log.write({"event": "finish", **summary})
        if patch_mode:
            from src.flow3d.evaluation.e2 import update_results_report
            update_results_report()
        print(f"Finished ({reason}) after {elapsed()/60:.1f} minutes. Outputs: {run_dir}", flush=True)
    except Exception as error:
        log.write({"event": "error", "step": step, "elapsed_seconds": elapsed(), "message": str(error)})
        write_json(run_dir / "summary.json", {"status": "failed", "step": step, "error": str(error)})
        if checkpoints is not None:
            checkpoints.save(state(), final=True)
        raise
    finally:
        if device_monitor is not None:device_monitor.close()
        if checkpoints is not None:
            checkpoints.close()
        log.close()
    return run_dir
