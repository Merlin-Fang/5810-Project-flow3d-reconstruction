"""Package the selected checkpoints in an external, verified inference-only release."""

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def restore(run, update, expected):
    import orbax.checkpoint as ocp
    from flax import nnx
    from experiments.cis5180_16k.engine import model_factory, source_hashes, state_hash
    from experiments.cis5180_16k.data import digest, read

    config = read(run / "config.json")
    checkpoint = run / "checkpoints" / f"update_{update:08d}"
    receipt = read(checkpoint / "receipt.json")
    if (receipt["updates"] != update or config["seed"] != 0
            or config["source_hashes"] != source_hashes()
            or any(receipt[k] != expected[k] for k in ("model_sha256", "config_sha256"))
            or digest(run / "config.json") != receipt["config_sha256"]):
        raise ValueError(f"Checkpoint identity or source mismatch: {checkpoint}")
    model = model_factory(config["model"], config["seed"], config)
    target = {"model": nnx.state(model)}
    args = ocp.args.PyTreeRestore(
        item=target, partial_restore=True,
        restore_args=ocp.checkpoint_utils.construct_restore_args(target),
    )
    with ocp.PyTreeCheckpointer() as checkpointer:
        nnx.update(model, checkpointer.restore(checkpoint / "state", args=args)["model"])
    if state_hash(model) != receipt["model_sha256"]:
        raise ValueError(f"Original model state SHA-256 mismatch: {checkpoint}")
    return model, receipt


def export_stage(run, update, expected, out):
    import numpy as np
    from experiments.cis5180_16k.data import digest
    from experiments.cis5180_16k.engine import state_hash
    from experiments.cis5180_16k.portable import _load_stage, parameter_arrays

    model, receipt = restore(run, update, expected)
    out.mkdir()
    sha = state_hash(model, params_only=True)
    weights = out / "weights.npz"
    np.savez_compressed(weights, **parameter_arrays(model))
    shutil.copyfile(run / "config.json", out / "config.json")
    identity = {
        "seed": 0, "update": update,
        "model_sha256": receipt["model_sha256"], "config_sha256": receipt["config_sha256"],
        "parameters_sha256": sha, "weights_sha256": digest(weights), "weights_bytes": weights.stat().st_size,
    }
    _load_stage(out, model.kind, identity)
    return identity


def verify_cvae(run, bundle, out):
    from experiments.cis5180_16k.data import digest, read
    from experiments.cis5180_16k.portable import parameter_arrays
    from team_completion import load_cvae_predictor

    expected = read(ROOT / "team_completion/data/cvae16k_seed0_u050000.json")
    metadata = read(bundle / "manifest.json")
    for key in ("weights_sha256", "source_model_sha256", "source_receipt_sha256"):
        if metadata[key] != expected[key]:
            raise ValueError(f"Frozen CVAE identity mismatch: {key}")
    if digest(run / "checkpoints/update_00050000/receipt.json") != expected["source_receipt_sha256"]:
        raise ValueError("Original CVAE receipt SHA-256 mismatch")
    model, _ = restore(run, 50000, {
        "model_sha256": expected["source_model_sha256"], "config_sha256": metadata["source_config_sha256"],
    })
    frozen = load_cvae_predictor(checkpoint_path=bundle, allow_cpu=True)
    original = parameter_arrays(model)
    arrays = parameter_arrays(frozen._model)
    prior_only = {name for name in original if name.split("/")[0] not in ("posterior", "posterior_encoder")}
    if arrays.keys() != prior_only or any(
        (array.shape, array.dtype, array.tobytes()) != (original[k].shape, original[k].dtype, original[k].tobytes())
        for k, array in arrays.items()
    ):
        raise ValueError("Frozen CVAE tensors differ from the original inference parameters")
    out.mkdir()
    for name, source in (("manifest.json", bundle / "manifest.json"), ("weights.npz", bundle / "weights.npz"),
                         ("config.json", run / "config.json")):
        shutil.copyfile(source, out / name)
    if digest(out / "weights.npz") != expected["weights_sha256"]:
        raise ValueError("Copied CVAE weights SHA-256 mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--cvae-bundle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Use an output directory outside the repository")
    os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", XLA_PYTHON_CLIENT_PREALLOCATE="false")

    import jax
    from experiments.cis5180_16k.data import read, digest
    from experiments.cis5180_16k.integrity import verify_sources

    verify_sources()
    if jax.default_backend() != "cpu":
        raise RuntimeError("Checkpoint export requires a CPU backend")
    root = args.run_root.resolve()
    fm = root / "CIS5180_fm_seed0"
    rfnet = root / "CIS5180_rfnet_seed0"
    rfnet_receipt = read(rfnet / "checkpoints/update_00120000/receipt.json")
    cache_path = Path(read(rfnet / "config.json")["coarse_cache"]) / "manifest.json"
    manifest = read(cache_path)
    fm_receipt = fm / "checkpoints/update_00050000/receipt.json"
    expected = read(ROOT / "runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/pipeline_identity.json")
    cache_sha = digest(cache_path)
    if (cache_sha != rfnet_receipt["cursor"]["source_cache_sha256"]
            or manifest["stage1_receipt_sha256"] != digest(fm_receipt)
            or manifest["stage1_model_sha256"] != expected["Stage1"]["model_sha256"]
            or (manifest["stage1_seed"], manifest["stage1_updates"], manifest["sampling"]) != (0, 50000, "Euler50")):
        raise ValueError("The RFNet cache manifest does not identify the selected FM state")

    out.mkdir(mode=0o700)
    verify_cvae(root / "CIS5180_cvae_seed0", args.cvae_bundle, out / "pcn_cvae16k")
    print("CVAE frozen parameters equal the original checkpoint", flush=True)
    jax.clear_caches()
    gc.collect()
    pair = out / "fm2048_rfnet16k"
    pair.mkdir()
    metadata = {"format": "fm2048_rfnet16k_inference_v1", "sampling": "Euler50",
                "source_cache_manifest_sha256": cache_sha}
    for kind, run, update, stage in (("fm", fm, 50000, "Stage1"), ("rfnet", rfnet, 120000, "Stage2")):
        metadata[kind] = export_stage(run, update, expected[stage], pair / kind)
        print(f"{kind} original model and exported parameters verified", flush=True)
        jax.clear_caches()
        gc.collect()
    (pair / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name, loader in (("pcn_cvae16k", "team_completion.load_cvae_predictor(checkpoint_path=directory)"),
                         ("fm2048_rfnet16k", "experiments.cis5180_16k.portable.load_portable_completion(directory)")):
        (out / name / "README.txt").write_text(
            f"{name}\n\n"
            "From the matching source checkout, extract this directory and use:\n"
            f"    {loader}\n\n"
            "Pass float32[B,2048,3] XYZ, bool[B,2048] validity, and an explicit JAX key.\n"
            "The predictor returns float32[B,16384,3] in native PCN coordinates.\n"
            "See docs/MODEL_INFERENCE_API.md in the repository for requirements.\n"
        )


if __name__ == "__main__":
    main()
