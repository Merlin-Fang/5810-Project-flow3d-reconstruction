"""Full-state Orbax checkpoints, including the FM's noise RNG stream."""

from pathlib import Path

from flax import nnx
import orbax.checkpoint as ocp


def checkpoint_state(model, optimizer, *, step, epoch, next_batch, best_score):
    return {"model": nnx.state(model), "optimizer": nnx.state(optimizer),
            "step": int(step), "epoch": int(epoch), "next_batch": int(next_batch),
            "best_score": float(best_score)}


def restore_model_parameters(model, checkpoint_dir):
    """Read the model subset and place arrays on the caller's current devices."""
    target = {"model": nnx.state(model, nnx.Param)}
    checkpointer = ocp.PyTreeCheckpointer()
    try:
        restored = checkpointer.restore(
            Path(checkpoint_dir) / "default", args=ocp.args.PyTreeRestore(
                item=target, partial_restore=True,
                restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
        nnx.update(model, restored["model"])
    finally:
        checkpointer.close()
    return model


class Checkpoints:
    def __init__(self, run_dir, config):
        self.rolling, self.permanent = (
            ocp.CheckpointManager(
                (Path(run_dir) / "checkpoints" / group).resolve(),
                item_handlers=ocp.StandardCheckpointHandler(),
                options=ocp.CheckpointManagerOptions(max_to_keep=keep))
            for group, keep in (("rolling", config.rolling_max_to_keep),
                                ("permanent", config.permanent_max_to_keep)))
        self.best = ocp.CheckpointManager(
            (Path(run_dir) / "checkpoints" / "best").resolve(),
            item_handlers=ocp.StandardCheckpointHandler(),
            options=ocp.CheckpointManagerOptions(max_to_keep=1))

    def save(self, state, *, best=False, final=False, periodic=False):
        step = state["step"]
        # Wait before taking another snapshot of this mutable NNX state.
        self.wait()
        if self.rolling.latest_step() != step:
            self.rolling.save(step, args=ocp.args.StandardSave(state))
        if best and self.best.latest_step() != step:
            self.best.save(step, args=ocp.args.StandardSave(state))
        if (final or periodic) and self.permanent.latest_step() != step:
            self.permanent.save(step, args=ocp.args.StandardSave(state))
        self.wait()

    def restore_latest(self, target):
        from models.utils import latest_manager
        step, manager = latest_manager((self.rolling, self.permanent))
        if manager is None:
            raise FileNotFoundError("no completed checkpoint in this run")
        metadata = manager.item_metadata(step)
        metadata = metadata.tree if hasattr(metadata, "tree") else metadata
        target = dict(target)
        if "snapshots_completed" in metadata:
            target.setdefault("snapshots_completed", 0)
        else:
            target.pop("snapshots_completed", None)
        # Optional progress fields added by newer runs must not break restores
        # into the older core model/optimizer checkpoint structure.
        return manager.restore(step, args=ocp.args.StandardRestore(target))

    def wait(self):
        for manager in (self.rolling, self.permanent, self.best):
            manager.wait_until_finished()

    def close(self):
        for manager in (self.rolling, self.permanent, self.best):
            manager.close()
