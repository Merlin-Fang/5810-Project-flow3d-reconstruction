"""Local run records and images, with optional W&B scalar logging."""

import importlib.metadata
import json
from pathlib import Path


PACKAGES = ("jax", "jaxlib", "flax", "optax", "orbax-checkpoint", "numpy", "scipy", "matplotlib", "ml-collections")


def dependency_versions():
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class MetricsLog:
    def __init__(self, run_dir, config=None, *, resume=False):
        self.path = Path(run_dir) / "logs" / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a", buffering=1)
        self.wandb = None
        if config is not None and config.use_wandb:
            import wandb
            identity_path = Path(run_dir) / "wandb.json"
            run_id = (json.loads(identity_path.read_text())["id"]
                      if resume and identity_path.exists() else wandb.util.generate_id())
            try:
                self.wandb = wandb.init(
                    project=config.wandb_project, name=Path(run_dir).name,
                    id=run_id, resume="allow", config=config.to_dict(),
                    dir=str(run_dir), mode=config.get("wandb_mode", "online"),
                    settings=wandb.Settings(x_disable_stats=True, console="off"))
                write_json(identity_path, {"id": run_id, "project": config.wandb_project})
                self.wandb.define_metric("step", hidden=True)
                self.wandb.define_metric("train/*", step_metric="step")
                self.wandb.define_metric("val/*", step_metric="step")
                self.wandb.define_metric("validation/*", step_metric="step")
            except BaseException:
                self.stream.close()
                raise

    def write(self, record):
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        if self.wandb is None:
            return
        event = record.get("event")
        if event == "start":
            self.wandb.config.update(
                {"trainable_parameters": record["parameters"]}, allow_val_change=True)
            return
        if event == "finish":
            self.wandb.summary.update({
                "best_validation_chamfer_l1": record["best_validation_chamfer_l1"],
                "elapsed_seconds": record["elapsed_seconds"],
                "final_step": record["step"],
                "status": record["status"],
                "stop_reason": record["stop_reason"],
            })
            return
        if event == "error":
            self.wandb.summary.update({"status": "failed", "error": record["message"]})
            return
        if event == "train":
            values = {f"train/{name}": record.get(name)
                      for name in ("loss", "learning_rate", "gradient_norm",'step_seconds',
                                   'cloud_examples_processed','patches_processed','target_points_processed')}
        elif event in {"validation", "final_validation"}:
            metrics = record["metrics"]
            values = {
                "val/chamfer_l1": metrics.get("chamfer_l1"),
                "val/chamfer_l2": metrics.get("chamfer_l2", metrics.get("refined_chamfer_l2")),
                "val/prediction_to_target": metrics.get(
                    "refined_prediction_to_target", metrics.get("prediction_to_target")),
                "val/target_to_prediction": metrics.get(
                    "refined_target_to_prediction", metrics.get("target_to_prediction")),
                "val/stage_one_chamfer_l1": metrics.get("stage_one_chamfer_l1"),
                "val/chamfer_delta": metrics.get("chamfer_delta"),
            }
            # Keep both historical namespaces readable; local metric names are unchanged.
            values.update({name.replace("val/", "validation/", 1): value
                           for name, value in list(values.items())})
        else:
            return  # Planning and resume details remain in the local log.
        payload = {name: value for name, value in values.items()
                   if isinstance(value, (int, float)) and not isinstance(value, bool)}
        if payload:
            self.wandb.log({"step": record["step"], **payload})

    def update_config(self, config):
        if self.wandb is not None:
            self.wandb.config.update(config.to_dict(), allow_val_change=True)

    def close(self):
        self.stream.close()
        if self.wandb is not None:
            self.wandb.finish()
