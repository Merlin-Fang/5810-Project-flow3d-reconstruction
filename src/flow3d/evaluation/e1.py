"""Validation-only E1 reports. Historical baseline files are opened read-only."""

import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from data_processing.batching import batch_to_model_arrays
from models import build_model, sample
from .evaluate import encode, evaluation_key, validation_ids
from .metrics import chamfer_distance
from src.flow3d.training.checkpoints import restore_model_parameters
from src.flow3d.training.logging import write_json


def geometry_image(example, prediction, path, *, title, section=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data_processing.visualization import plot_clouds
    clouds = {"Partial Observation": example.observation,
              "Prediction": prediction, "Ground Truth": example.target}
    if section:
        # Fixed native-coordinate cross section, never normalized or resampled.
        clouds = {name: x[np.abs(x[:, 0]) < .025] for name, x in clouds.items()}
        if any(len(x) == 0 for x in clouds.values()):
            return None
    figure = plot_clouds(clouds, views=((25,45),(15,135)), point_size=.7, title=title)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(path, dpi=160)
    finally:
        plt.close(figure)
    return str(path)


def interaction_diagnostics(model, conditioning, *, seed=2026, n_points=16384):
    x = jax.random.normal(jax.random.key(seed), (2, n_points, 3))
    t = jnp.full((2, n_points), .5)
    tokens = jnp.broadcast_to(conditioning[None], (2, *conditioning.shape))
    h = model.decoder.point_features(x, t)
    values = model.decoder.interaction.diagnostics(h)
    output = model.decoder(x, t, tokens)
    changed = x.at[:, 1:, :].add(jnp.array([.5, -.3, .2]))
    perturbation = model.decoder(changed, t, tokens)[:, 0] - output[:, 0]
    disabled = model.decoder(x, t, tokens, interaction_enabled=False)
    permutation = jax.random.permutation(jax.random.key(seed+1), n_points)
    permuted = model.decoder(x[:,permutation], t[:,permutation], tokens)
    values.update(other_points_query_velocity_change=jnp.linalg.norm(perturbation,axis=-1).mean(),
                  feedback_velocity_change=jnp.linalg.norm(output-disabled,axis=-1).mean(),
                  permutation_max_abs_error=jnp.max(jnp.abs(permuted-output[:,permutation])))
    return {k: float(v) for k,v in values.items()}


def full_validation(model, config, dataset):
    records, predictions = [], {}
    for index, obj in enumerate(dataset.val_ids):
        batch = dataset.batch("val",[(obj,0)])
        observations, mask, _ = batch_to_model_arrays(batch,width=config.input_pad_width)
        observations, mask = jax.device_put(observations), jax.device_put(mask)
        key = evaluation_key(config,obj,index)
        def generate():
            tokens = encode(model,observations,mask)[0]
            return sample(model,config,tokens,key,16384)
        if index == 0:
            generate().block_until_ready()  # compile/warmup excluded
        start = time.perf_counter()
        prediction = generate(); prediction.block_until_ready()
        seconds = time.perf_counter()-start
        prediction = np.asarray(prediction)
        if prediction.shape != (16384,3) or not np.isfinite(prediction).all():
            raise FloatingPointError("invalid full-cloud validation output")
        records.append(dict(object_id=obj,view=0,generation_key=np.asarray(jax.random.key_data(key)).tolist(),
                            inference_seconds=seconds,**chamfer_distance(prediction,batch.targets[0])))
        predictions[obj] = prediction
    metrics = {k:float(np.mean([r[k] for r in records])) for k in
               ("chamfer_l1","chamfer_l2","prediction_to_target","target_to_prediction","inference_seconds")}
    metrics['n_clouds'] = len(records)
    return metrics, records, predictions


def evaluate_experiment(model, config, dataset, run_dir, selected_step):
    if set(dataset.ids) != {'train','val'}:
        raise ValueError("E1 evaluation requires an explicitly train/validation-only loader")
    destination = Path(run_dir)/'evaluation'; destination.mkdir(parents=True,exist_ok=True)
    metrics, records, predictions = full_validation(model,config,dataset)
    ordered = sorted(records,key=lambda r:r['chamfer_l1'])
    chosen = [('strong',ordered[0]),('median',ordered[len(ordered)//2]),('poor',ordered[-1])]
    for label,row in chosen:
        obj = row['object_id']; example = dataset.example('val',obj,view=0)
        np.save(destination/f'{label}_prediction.npy',predictions[obj])
        geometry_image(example,predictions[obj],destination/f'{label}_geometry.png',
                       title=f"{config.experiment_id} | {label} | {obj} | CD {row['chamfer_l1']:.6f}")
        geometry_image(example,predictions[obj],destination/f'{label}_section_x.png',
                       title=f"{label} | native slice abs(x) < 0.025",section=True)
    ids = validation_ids(dataset,4)
    sampling = []
    for obj in ids:
        example = dataset.example('val',obj,view=0)
        obs,mask,_ = batch_to_model_arrays(dataset.batch('val',[(obj,0)]),width=config.input_pad_width)
        tokens = encode(model,jax.device_put(obs),jax.device_put(mask))[0]
        for seed,steps in [(s,50) for s in (2026,2027,2028)] + [(2026,20),(2026,100)]:
            cfg = ConfigDict(config.to_dict()); cfg.num_integration_steps = steps
            key = evaluation_key(cfg,obj,0,seed=seed)
            prediction = np.asarray(sample(model,cfg,tokens,key,16384))
            name = f"{obj.split('/')[-1]}_seed_{seed}_steps_{steps}"
            np.save(destination/f'{name}.npy',prediction)
            geometry_image(example,prediction,destination/f'{name}.png',title=f'{obj} | seed {seed} | Euler {steps}')
            sampling.append(dict(object_id=obj,seed=seed,euler_steps=steps,**chamfer_distance(prediction,example.target)))
    first = dataset.batch('val',[(ids[0],0)])
    obs,mask,_ = batch_to_model_arrays(first,width=config.input_pad_width)
    tokens = encode(model,jax.device_put(obs),jax.device_put(mask))[0]
    diagnostic = interaction_diagnostics(model,tokens)
    baseline_dir = Path(config.e1_baseline_run)
    original = json.loads((baseline_dir/'config.json').read_text())
    base_config = ConfigDict(original)
    # Only evaluation protocol is overridden; no historical artifact is modified.
    base_config.num_integration_steps = 50
    base_config.eval_seed = config.eval_seed
    base_config.eval_seed_protocol = config.eval_seed_protocol
    base_config.data_splits = ('train','val'); base_config.use_wandb = False
    baseline = build_model(base_config)
    baseline_checkpoint = baseline_dir/'checkpoints/best'/str(config.e1_baseline_step)
    restore_model_parameters(baseline,baseline_checkpoint)
    base_metrics, base_records, _ = full_validation(baseline,base_config,dataset)
    base_by_id = {r['object_id']:r for r in base_records}
    paired = [dict(object_id=r['object_id'],vanilla=base_by_id[r['object_id']],experiment=r,
                   chamfer_delta=r['chamfer_l1']-base_by_id[r['object_id']]['chamfer_l1']) for r in records]
    deltas = np.array([r['chamfer_delta'] for r in paired])
    result = dict(experiment_id=config.experiment_id,checkpoint_step=selected_step,
                  checkpoint_path=str(Path(run_dir)/'checkpoints/best'/str(selected_step)),
                  metrics=metrics,per_cloud=records,interaction=diagnostic,sampling=sampling,
                  selected_examples={label:row for label,row in chosen},
                  baseline=dict(run_dir=str(baseline_dir),checkpoint_path=str(baseline_checkpoint),
                                historical_config=original,config_sha256=hashlib.sha256((baseline_dir/'config.json').read_bytes()).hexdigest(),
                                evaluation_overrides=dict(num_integration_steps=50,eval_seed=config.eval_seed,
                                                          eval_seed_protocol=config.eval_seed_protocol),
                                historical_training_time='per_point',metrics=base_metrics),
                  paired=paired,improved=int((deltas<0).sum()),regressed=int((deltas>0).sum()),
                  mean_delta=float(deltas.mean()),median_delta=float(np.median(deltas)),test_evaluated=False,
                  limitation='Historical vanilla uses per-point time; E1 uses shared cloud time. Single-GT PCN scores do not establish multimodal coherence.')
    write_json(Path(run_dir)/'validation_comparison.json',result)
    training_curves(run_dir)
    return result


def training_curves(run_dir):
    """Plot actual local loss, LR and selection-CD history, without re-running models."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run_dir=Path(run_dir)
    records=[json.loads(line) for line in (run_dir/'logs/metrics.jsonl').read_text().splitlines()]
    train=[r for r in records if r.get('event')=='train']
    val=[r for r in records if r.get('event')=='validation']
    figure,axes=plt.subplots(1,3,figsize=(14,4))
    axes[0].plot([r['step'] for r in train],[r['loss'] for r in train]); axes[0].set_yscale('log')
    axes[1].plot([r['step'] for r in train],[r['learning_rate'] for r in train])
    axes[2].plot([r['step'] for r in val],[r['metrics']['chamfer_l1'] for r in val],marker='o'); axes[2].set_yscale('log')
    for ax,title in zip(axes,['Training velocity MSE','Learning rate','Fixed-subset validation CD-L1']):
        ax.set(title=title,xlabel='Optimizer update'); ax.grid(alpha=.3)
    figure.tight_layout()
    try:
        figure.savefig(run_dir/'evaluation/training_curves.png',dpi=160)
    finally:
        plt.close(figure)
