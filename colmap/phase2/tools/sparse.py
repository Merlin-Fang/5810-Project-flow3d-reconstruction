"""Conservative CUDA sparse reconstruction. Every invocation needs a NEW run path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from PIL import Image
from safety import run


def option(help_text, *names):
    for name in names:
        if "--" + name in help_text:
            return "--" + name
    raise RuntimeError(f"Installed CLI lacks required option: {names}")


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=root / "HONA_2048")
    parser.add_argument("--colmap", type=Path, default=root / "envs/colmap-cuda/bin/colmap")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="Explicitly authorized GPU UUID")
    parser.add_argument("--gpu-authorized", action="store_true", required=True)
    parser.add_argument("--names", nargs="+", help="Ordered subset of original filenames")
    parser.add_argument("--resolution", type=int, choices=[1024, 1600, 2048], default=1024)
    parser.add_argument("--features", type=int, choices=[2048, 4096, 8192], default=2048)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--rois", type=Path, default=root / "setup/vehicle_rois.json")
    args = parser.parse_args()
    args.images = args.images.resolve()
    args.colmap = args.colmap.resolve()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing existing output: {out}")
    if not args.colmap.is_file():
        raise FileNotFoundError(args.colmap)
    if not 1 <= args.seconds <= 900:
        parser.error("--seconds must be 1..900")
    if shutil.disk_usage(root).free < 10 * 1024**3:
        raise RuntimeError("Less than 10 GiB free; stopping before reconstruction")
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.names:
        if len(set(args.names)) != len(args.names) or any(Path(n).name != n for n in args.names):
            raise ValueError("Subset must have unique plain filenames")
        files = [args.images / n for n in args.names]
    if not 2 <= len(files) <= 13:
        raise ValueError("This conservative pipeline accepts 2..13 images")
    records = []
    for p in files:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.load()
            if max(im.size) > 2048 or im.getexif().get(274, 1) != 1:
                raise ValueError(f"Unexpected image size/orientation: {p}")
            records.append(dict(name=p.name, width=im.width, height=im.height,
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest(), size_bytes=p.stat().st_size))
    if len({r['sha256'] for r in records}) != len(records):
        raise ValueError("Duplicate image content")
    if len({(r['width'], r['height']) for r in records}) != 1:
        raise ValueError("Shared-camera assumption requires equal image dimensions")
    out.mkdir(parents=True, exist_ok=False)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(camera_model="SIMPLE_RADIAL", single_camera=True,
                  first_octave=0, threads=2, gpu_cli_index=0, guided_matching=True, max_num_matches=args.features,
                  camera_assumption="Same phone/lens and dimensions; approximate focal initialization, refined intrinsics",
                  image_manifest=records)
    config['tool_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in Path(__file__).parent.glob('*.py')}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "image_list.txt").write_text("\n".join(p.name for p in files) + "\n")
    receipts = {}
    def stage(name, command, gpu=False, seconds=None):
        print(f"Starting {name}", flush=True)
        result = run(command, out / "stages" / name, seconds or args.seconds,
                     args.gpu if gpu else None)
        receipts[name] = result
        return result
    try:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
        stage("version", [args.colmap, "-h"], seconds=15)
        version = (out / "stages/version/stdout.log").read_text() + (out / "stages/version/stderr.log").read_text()
        if "with CUDA" not in version:
            raise RuntimeError("COLMAP help does not advertise CUDA")
        helps = {}
        for command in ("feature_extractor", "exhaustive_matcher", "mapper", "model_analyzer", "model_converter"):
            stage("help_" + command, [args.colmap, command, "-h"], seconds=15)
            folder = out / "stages" / ("help_" + command)
            helps[command] = (folder / "stdout.log").read_text() + (folder / "stderr.log").read_text()
        h = helps['feature_extractor']
        extract = [args.colmap, 'feature_extractor', '--database_path', out / 'database.db',
                   '--image_path', args.images, '--image_list_path', out / 'image_list.txt',
                   '--ImageReader.camera_model', 'SIMPLE_RADIAL', '--ImageReader.single_camera', '1',
                   option(h,'FeatureExtraction.num_threads','SiftExtraction.num_threads'),'2',
                   option(h,'FeatureExtraction.use_gpu','SiftExtraction.use_gpu'),'1',
                   option(h,'FeatureExtraction.gpu_index','SiftExtraction.gpu_index'),'0',
                   option(h,'FeatureExtraction.max_image_size','SiftExtraction.max_image_size'),str(args.resolution),
                   '--SiftExtraction.max_num_features',str(args.features),'--SiftExtraction.first_octave','0']
        stage('extraction', extract, gpu=True)
        log = (out / 'stages/extraction/stderr.log').read_text() + (out / 'stages/extraction/stdout.log').read_text()
        if not any(v in log.lower() for v in ('sift gpu', 'sift feature extractor (gpu)', 'cuda')):
            raise RuntimeError('Extraction log did not verify GPU extractor')
        h = helps['exhaustive_matcher']
        matching = [args.colmap,'exhaustive_matcher','--database_path',out/'database.db',
                    option(h,'FeatureMatching.num_threads','SiftMatching.num_threads'),'2',
                    option(h,'FeatureMatching.use_gpu','SiftMatching.use_gpu'),'1',
                    option(h,'FeatureMatching.gpu_index','SiftMatching.gpu_index'),'0',
                    option(h,'FeatureMatching.max_num_matches','SiftMatching.max_num_matches'),str(args.features),
                    '--ExhaustiveMatching.block_size','4',
                    option(h,'FeatureMatching.guided_matching','SiftMatching.guided_matching'),'1']
        stage('matching',matching,gpu=True)
        with sqlite3.connect(out/'database.db') as db:
            table = dict(images=db.execute('select count(*) from images').fetchone()[0],
                         keypoints=db.execute('select sum(rows) from keypoints').fetchone()[0],
                         verified_pairs=db.execute('select count(*) from two_view_geometries where rows>0').fetchone()[0])
        (out/'database_summary.json').write_text(json.dumps(table,indent=2)+'\n')
        (out/'sparse').mkdir()
        h = helps['mapper']
        mapping = [args.colmap,'mapper','--database_path',out/'database.db',
                   '--image_path',args.images,'--output_path',out/'sparse',
                   '--Mapper.num_threads','2','--Mapper.min_model_size',str(min(3,len(files))),
                   '--Mapper.multiple_models','1']
        if '--Mapper.ba_use_gpu' in h:
            mapping += ['--Mapper.ba_use_gpu','0']
        if '--random_seed' in h:
            mapping += ['--random_seed','0']
        stage('mapping',mapping)
        models = sorted(p for p in (out/'sparse').iterdir() if p.is_dir() and (p/'images.bin').exists())
        for model in models:
            stage('analysis_'+model.name,[args.colmap,'model_analyzer','--path',model])
            stage('ply_'+model.name,[args.colmap,'model_converter','--input_path',model,
                                    '--output_path',out/f'component_{model.name}.ply','--output_type','PLY'])
            text_dir = out/'text'/model.name
            text_dir.mkdir(parents=True)
            stage('text_'+model.name,[args.colmap,'model_converter','--input_path',model,
                                     '--output_path',text_dir,'--output_type','TXT'])
        if models:
            inspect_command = [sys.executable,root/'tools/inspect_model.py',
                               '--run',out,'--images',args.images]
            if args.rois.exists():
                inspect_command += ['--rois',args.rois.resolve()]
            stage('inspection',inspect_command)
        status = dict(status='completed' if models else 'no_model',components=len(models),
                      input_images=len(files),stages=receipts)
    except BaseException as exc:
        status = dict(status='failed',error=repr(exc),stages=receipts)
        raise
    finally:
        (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__ == '__main__':
    main()
