"""One NumPy/SciPy evaluation path for every exported model family."""
import csv
from pathlib import Path
import numpy as np
from .artifacts import development_manifest, load_prediction, records, json_write, digest


def load_development_data(path):
    from data_processing import PointCloudDataset
    data = PointCloudDataset(path, splits=('val',), verify=True)
    manifest = development_manifest()
    if list(data.val_ids) != manifest['object_ids']:
        raise ValueError('Validation IDs/order differ from the frozen100-car cohort')
    for name, sha in manifest['prepared_geometry_sha256'].items():
        if digest(Path(path) / name) != sha:
            raise ValueError('Released validation geometry differs: ' + name)
    return data


def evaluate(prediction_root, dataset_dir, output_dir, *, require_full=True):
    from src.flow3d.evaluation.metrics import chamfer_distance
    data = load_development_data(dataset_dir)
    groups = {}
    for path in records(prediction_root):
        xyz, meta = load_prediction(path)
        model = meta['model']
        cp = meta['checkpoint'] or {}
        group = (model['name'], model['version'], model['training_seed'], meta['inference']['seed'], cp.get('id'), cp.get('sha256'))
        by_object = groups.setdefault(group, {})
        identity = (meta['object_id'], meta['view'])
        if identity in by_object:
            raise ValueError('Duplicate model/seed/object/view prediction; no best-of-K selection is permitted')
        by_object[identity] = (xyz, meta)
    if not groups:
        raise ValueError('No complete prediction artifacts found')
    rows, summaries = [], []
    metric_fields = ['chamfer_l1', 'chamfer_l2', 'prediction_to_target', 'target_to_prediction']
    for group, objects in sorted(groups.items(), key=lambda item: str(item[0])):
        if require_full and set(objects) != {(obj, 0) for obj in data.val_ids}:
            raise ValueError('Full comparison requires exactly100 canonical objects,view0 per model/seed')
        group_rows = []
        for obj in data.val_ids:
            if (obj, 0) not in objects:
                continue
            xyz, meta = objects[obj, 0]
            scores = chamfer_distance(xyz, data.ground_truth('val', obj))
            row = dict(model=group[0], model_version=group[1], training_seed=group[2], inference_seed=group[3],
                       object_id=obj, view=0, checkpoint_id=group[4], checkpoint_sha256=(meta['checkpoint'] or {}).get('sha256'), **scores)
            rows.append(row)
            group_rows.append(row)
        summaries.append(dict(model=group[0], model_version=group[1], training_seed=group[2], inference_seed=group[3],
                              checkpoint_id=group[4], checkpoint_sha256=group[5], n_objects=len(group_rows), full_development_cohort=len(group_rows) == 100,
                              **{name: float(np.mean([r[name] for r in group_rows])) for name in metric_fields}))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'per_object.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_write(out / 'per_object.json', rows)
    json_write(out / 'summary.json', dict(schema='pcn_completion_evaluation_v1', groups=summaries,
               protocol='16384 predictions vs fullGT16384; canonical half-symmetric CD-L1/L2; equal car weights; native coordinates; no alignment or oracle selection'))
    return summaries


def render(prediction_root, dataset_dir, object_ids, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = load_development_data(dataset_dir)
    wanted = set(object_ids)
    clouds = {}
    for path in records(prediction_root):
        xyz, meta = load_prediction(path)
        if meta['object_id'] in wanted:
            model = meta['model']
            label = f"{model['name']} /train{model['training_seed']} /infer{meta['inference']['seed']}"
            slot = clouds.setdefault(meta['object_id'], {})
            if label in slot:
                raise ValueError('Choose one checkpoint per model/training/inference-seed before rendering')
            slot[label] = xyz
    if set(clouds) != wanted or len({tuple(sorted(v)) for v in clouds.values()}) != 1:
        raise ValueError('Every selected object needs the same actual model/seed predictions')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    protocol = []
    for obj in object_ids:
        ex = data.example('val', obj, view=0)
        preferred = {'kde': 0, 'pcn_cvae16k': 1, 'fm_rfnet16k': 2}
        labels = sorted(clouds[obj], key=lambda s: (preferred.get(s.split(' /')[0], 99), s))
        names = ['Partial', 'GT16K'] + labels
        arrays = [ex.observation, ex.target] + [clouds[obj][k] for k in labels]
        limit = max(.55, max(float(np.abs(a).max()) for a in arrays) * 1.025)
        fig = plt.figure(figsize=(3.2 * len(names), 8.4))
        for row, (elev, azim) in enumerate([(20, -55), (0, -90), (90, -90)]):
            for col, (name, a) in enumerate(zip(names, arrays)):
                ax = fig.add_subplot(3, len(names), row * len(names) + col + 1, projection='3d')
                ax.scatter(a[:, 0], a[:, 2], a[:, 1], s=.65, c=a[:, 1], cmap='viridis', vmin=-.2, vmax=.35, linewidths=0)
                ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
                ax.set_box_aspect((1, 1, 1), zoom=1.5)
                ax.view_init(elev=elev, azim=azim)
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(name, fontsize=9)
        fig.suptitle(f'{obj} /view0 | Y up, native bounds ±{limit:.3f}; all points shown')
        fig.subplots_adjust(left=.005, right=.995, bottom=.005, top=.88, wspace=.01, hspace=-.1)
        figure = out / (obj.split('/')[-1] + '.png')
        fig.savefig(figure, dpi=180)
        plt.close(fig)
        protocol.append(dict(object_id=obj, view=0, figure=figure.name, shared_axis_limit=limit, columns=names))
    json_write(out / 'protocol.json', dict(objects=protocol, axes='plot(X,Z,Y); Y up', marker_area=.65,
               views=[[20, -55], [0, -90], [90, -90]], all_points_shown=True, no_coordinate_clipping=True))
