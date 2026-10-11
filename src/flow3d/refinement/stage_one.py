"""Verify and restore only the completed best checkpoint, then freeze it."""

import hashlib
import json
from pathlib import Path

from data_processing.prepare import sha256_file


def inspect_stage_one(config, dataset=None):
    run_dir = Path(config.stage_one.run_dir).expanduser().resolve()
    if config.stage_one.checkpoint_group != "best":
        raise ValueError("stage one must use the best checkpoint")
    saved = json.loads((run_dir / "config.json").read_text())
    group = run_dir / "checkpoints" / "best"
    steps = [int(p.name) for p in group.iterdir() if p.is_dir() and p.name.isdigit()
             and (p / "_CHECKPOINT_METADATA").is_file()]
    if not steps:
        raise FileNotFoundError(f"no completed best checkpoint under {group}")
    step = max(steps)
    if config.stage_one.expected_step is not None and step != config.stage_one.expected_step:
        raise ValueError(f"best checkpoint is step {step}, expected {config.stage_one.expected_step}")
    checkpoint = group / str(step)
    metadata = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    if not metadata.get("commit_timestamp_nsecs") or not (checkpoint / "default/_METADATA").is_file():
        raise ValueError("stage-one checkpoint is incomplete")
    for field in ("in_dim", "embedding_dim", "encoder", "decoder", "input_protocol",
                  "n_target_points", "n_gt_points", "dataset_version"):
        value = config[field].to_dict() if hasattr(config[field], "to_dict") else config[field]
        if saved[field] != value:
            raise ValueError(f"stage-one checkpoint/config mismatch: {field}")
    if saved["model_name"] not in {"ca_enc_fm", "cross_attn"} or saved["coupling"] != "independent":
        raise ValueError("stage-one checkpoint must be the original independent FM")
    if config.stage_one.num_integration_steps < 1:
        raise ValueError("stage-one Euler count must be positive")
    environment = json.loads((run_dir / "environment.json").read_text())
    if dataset is not None and environment["data_fingerprint"] != dataset.manifest["fingerprint"]:
        raise ValueError("stage-one checkpoint was trained on a different dataset")
    digest = hashlib.sha256()
    for path in sorted(checkpoint.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(checkpoint)).encode())
            digest.update(sha256_file(path).encode())
    identity = {"run_dir": str(run_dir), "checkpoint_path": str(checkpoint), "step": step,
                "checkpoint_sha256": digest.hexdigest(),
                "config_sha256": sha256_file(run_dir / "config.json"),
                "data_fingerprint": environment["data_fingerprint"]}
    saved["num_integration_steps"] = int(config.stage_one.num_integration_steps)
    saved["use_wandb"] = False
    return saved, identity


def freeze_model(model):
    """Remove all Param leaves, including the encoder; stop gradients at leaves."""
    import jax
    from flax import nnx

    class FrozenParameter(nnx.Variable):
        pass

    model.eval()
    for path, value in list(nnx.iter_graph(model)):
        if not isinstance(value, nnx.Param):
            continue
        parent = model
        for part in path[:-1]:
            parent = parent[part] if isinstance(part, int) else getattr(parent, part)
        frozen = FrozenParameter(jax.lax.stop_gradient(value[...]))
        if isinstance(path[-1], int):
            parent[path[-1]] = frozen
        else:
            setattr(parent, path[-1], frozen)
    if jax.tree.leaves(nnx.state(model, nnx.Param)):
        raise RuntimeError("stage one still contains trainable parameters")
    return model


def load_stage_one(config, dataset=None):
    from ml_collections import ConfigDict
    from models import build_model
    from src.flow3d.training.checkpoints import restore_model_parameters

    saved, identity = inspect_stage_one(config, dataset)
    stage_config = ConfigDict(saved)
    model = build_model(stage_config)
    restore_model_parameters(model, identity["checkpoint_path"])
    return freeze_model(model), stage_config, identity
