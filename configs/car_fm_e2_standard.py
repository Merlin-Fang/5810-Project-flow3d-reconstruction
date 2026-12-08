"""E2.1 standard Gaussian local PatchFM; common geometry is resolved before launch."""

from pathlib import Path
import json
from ml_collections import ConfigDict
from .car_fm_capacity_baseline import get_config as base_config


def get_config():
    c = base_config()
    root = Path(__file__).resolve().parents[1]
    c.model_name = 'patch_fm'
    c.experiment_id = c.run_name = c.variant = 'E2.1_standard_patch'
    c.source_distribution = 'standard'
    c.source_sigma = .05  # resolved once from common TRAIN geometry statistics
    c.geometry_manifest = str(root/'runs/e2_shared/geometry_selection.json')
    c.geometry_checkpoint = ''
    c.geometry_checkpoint_sha256 = ''
    c.assignment_cache = ''
    c.patch = ConfigDict(dict(n_anchors=64,patches_per_cloud=8,points_per_patch=256,
                             candidates=768,local_slices=16,
                             cache_root=str(root/'runs/e2_shared/patch_cache'),cache_path=''))
    c.batch_size = 16
    c.num_epochs = 64  # upper bound; fixed 60,000 updates stop the run
    c.data_splits = ('train','val')
    c.eval_n_clouds = 8
    c.eval_seed_protocol = 'object_hash_v1'
    c.final_e2_evaluation = True
    c.wandb_mode = 'offline'
    c.permanent_every_evals = 1
    c.noise_seed = 30001
    c.time_seed = 30002
    c.patch_selection_seed = 20001
    c.neighbor_sampling_seed = 20002
    selection=root/'runs/e2_shared/batch_selection.json'
    if selection.exists():
        c.batch_size=int(json.loads(selection.read_text())['batch_size'])
    return c
