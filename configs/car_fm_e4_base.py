"""E4 dedicated-runner configuration; no generic 60K training entry point."""
from .base import get_config as base


def get_arm(arm):
    c=base();c.model_name='e4_coarse_conditioning';c.arm=arm;c.seed=0
    c.run_name='E4_'+arm;c.data_splits=('train','val');c.use_wandb=False
    c.embedding_dim=128;c.batch_size=4;c.n_target_points=512;c.eval_n_points=512
    c.encoder.hidden_dim=128;c.encoder.num_layers=3;c.encoder.num_slices=32
    c.decoder.hidden_dim=128;c.decoder.num_layers=3;c.decoder.num_heads=4
    c.num_steps=2000;c.optimizer_horizon=60000;c.warmup_steps=100
    c.learning_rate=1e-4;c.end_learning_rate=1e-5;c.gradient_clip_norm=1.
    c.eval_seed=2026;c.eval_seed_protocol='object_hash_v1';c.num_integration_steps=50
    c.encoder_checkpoint='runs/car_fm_capacity_baseline_20261011_174741_628752/checkpoints/best/60000'
    c.seed_updates=6000;c.seed_batch_size=4;c.seed_optimizer_horizon=6000
    return c
