"""Run python -m team_completion --help; lightweight commands never import JAX."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from .artifacts import (development_manifest, export_prediction, export_ply, load_prediction,
                        stable_object_seed, digest, json_write)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('fetch-weights');s.add_argument('--source');s.add_argument('--out', required=True)
    s = sub.add_parser('example');s.add_argument('--data', required=True);s.add_argument('--object-id', required=True);s.add_argument('--out', required=True)
    s = sub.add_parser('export-cvae');s.add_argument('--data', required=True);s.add_argument('--checkpoint', required=True);s.add_argument('--out', required=True);s.add_argument('--seed', type=int, default=2026);s.add_argument('--limit', type=int, default=100)
    s = sub.add_parser('mock');s.add_argument('--data', required=True);s.add_argument('--out', required=True);s.add_argument('--seed', type=int, default=2026);s.add_argument('--limit', type=int, default=1)
    s = sub.add_parser('evaluate');s.add_argument('--data', required=True);s.add_argument('--predictions', required=True);s.add_argument('--out', required=True);s.add_argument('--allow-subset', action='store_true')
    s = sub.add_parser('render');s.add_argument('--data', required=True);s.add_argument('--predictions', required=True);s.add_argument('--objects', nargs='+', required=True);s.add_argument('--out', required=True)
    s = sub.add_parser('convert');s.add_argument('--prediction', required=True);s.add_argument('--npy');s.add_argument('--ply')
    args = p.parse_args()
    if args.command == 'fetch-weights':
        reference = json.loads(Path(__file__).with_name('data').joinpath('cvae16k_seed0_u050000.json').read_text())
        source = Path(args.source or reference['shared_storage'])
        if not source.is_dir():
            raise FileNotFoundError('Weights are on lab shared storage, not GitHub. Obtain the bundle at ' + str(source))
        manifest = json.loads((source / 'manifest.json').read_text())
        if manifest['weights_sha256'] != reference['weights_sha256'] or digest(source / 'weights.npz') != reference['weights_sha256']:
            raise ValueError('Published reference checksum mismatch')
        out = Path(args.out);out.mkdir(parents=True, exist_ok=False)
        for name in ['manifest.json', 'weights.npz']:
            shutil.copyfile(source / name, out / name)
        assert digest(out / 'weights.npz') == reference['weights_sha256']
        print(out.resolve());return
    if args.command == 'convert':
        xyz, _ = load_prediction(args.prediction)
        if not args.npy and not args.ply:
            p.error('convert requires --npy and/or --ply')
        if args.npy:
            with Path(args.npy).open('xb') as f:np.save(f, xyz, allow_pickle=False)
        if args.ply:export_ply(args.ply, xyz)
        return
    if args.command == 'evaluate':
        from .evaluation import evaluate
        print(json.dumps(evaluate(args.predictions, args.data, args.out, require_full=not args.allow_subset), indent=2));return
    if args.command == 'render':
        from .evaluation import render
        render(args.predictions, args.data, args.objects, args.out);return
    from .evaluation import load_development_data
    data = load_development_data(args.data)
    if args.command == 'example':
        if args.object_id not in data.val_ids:raise ValueError('Object is not in the development cohort')
        ex = data.example('val', args.object_id, view=0)
        partial = np.zeros((1, 2048, 3), np.float32);mask = np.zeros((1, 2048), bool)
        partial[0, :len(ex.observation)] = ex.observation;mask[0, :len(ex.observation)] = True
        with Path(args.out).open('xb') as f:np.savez(f, partial=partial, mask=mask)
        return
    if not 1 <= args.limit <= 100:raise ValueError('limit must be1..100')
    if args.command == 'export-cvae':
        import jax
        from . import load_cvae_predictor
        from .cvae import object_key
        predictor = load_cvae_predictor(checkpoint_path=args.checkpoint)
    for obj in data.val_ids[:args.limit]:
        ex = data.example('val', obj, view=0)
        if args.command == 'mock':
            # Format smoke test only: not a KDE baseline or research result.
            object_seed = stable_object_seed(args.seed, obj)
            rng = np.random.default_rng(object_seed)
            xyz = ex.observation[rng.integers(0, len(ex.observation), 16384)]
            model_name, version, training_seed, checkpoint = 'mock_observation_resampler', 'format_test_v1', None, None
            reproduction = dict(rng='NumPy.default_rng/PCG64', object_seed=object_seed, purpose='Format smoke test, not KDE')
        else:
            key = object_key(args.seed, obj)[None]
            partial = np.zeros((1, 2048, 3), np.float32);mask = np.zeros((1, 2048), bool)
            partial[0, :len(ex.observation)] = ex.observation;mask[0, :len(ex.observation)] = True
            xyz = np.asarray(predictor(partial, mask, key))[0]
            model_name, version, training_seed = 'pcn_cvae16k', 'v1', predictor.metadata['training_seed']
            checkpoint = dict(id=predictor.metadata['id'], sha256=predictor.metadata['weights_sha256'])
            reproduction = dict(rng='JAX', policy='SHA256(object_id|view0) thenfold_in(PRNGKey(base_seed),hash)', base_seed=args.seed)
        path = export_prediction(args.out, xyz, model_name=model_name, model_version=version, training_seed=training_seed,
                                 inference_seed=args.seed, object_id=obj, checkpoint=checkpoint, reproducibility=reproduction)
        print(path, flush=True)


if __name__ == '__main__':main()
