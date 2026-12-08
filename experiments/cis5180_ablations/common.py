"""Standard-library process control and immutable experiment provenance."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'runs/CIS5180_CVAE_ablations_20261119'
PYTHON = '/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python'
FLAGS = '--xla_gpu_deterministic_ops=true --xla_gpu_enable_scatter_determinism_expander=true --xla_gpu_enable_triton_gemm=false'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    def convert(x):
        if hasattr(x, 'tolist'):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False, default=convert)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def identity(pid):
    try:
        p = Path(f'/proc/{int(pid)}')
        fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        if p.stat().st_uid != os.getuid() or fields[0] == 'Z':
            return None
        return dict(pid=int(pid), start_ticks=fields[19], command=(p / 'cmdline').read_bytes().replace(b'\0', b' ').decode())
    except (OSError, ValueError):
        return None


def alive(record):
    actual = identity(record['pid']) if record else None
    return bool(actual and actual['start_ticks'] == record['start_ticks'])


def environment(gpu):
    assert gpu in [0, 1, 2]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', JAX_PLATFORMS='cuda',
               XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_FLAGS=FLAGS, PYTHONUNBUFFERED='1',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               JAX_COMPILATION_CACHE_DIR='/tmp/cis5180_ablation_compilation_cache',
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='1')
    return env


def availability(gpu):
    """Admission only. Never polls for sharing or signals existing workloads."""
    assert gpu in [0, 1, 2]
    import pynvml as nv
    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(gpu)
        apps = nv.nvmlDeviceGetComputeRunningProcesses(h)
        try:
            graphics = nv.nvmlDeviceGetGraphicsRunningProcesses(h)
        except nv.NVMLError:
            graphics = []
        mem = nv.nvmlDeviceGetMemoryInfo(h, version=nv.nvmlMemory_v2)
        result = dict(GPU=gpu, UTC=utc(), uuid=nv.nvmlDeviceGetUUID(h), free_bytes=mem.free,
                      used_bytes=mem.used, PIDs=sorted({x.pid for x in apps + graphics}))
        if result['PIDs'] or mem.used > 256 * 2**20 or mem.free < 12 * 2**30:
            raise RuntimeError('GPU_UNAVAILABLE: ' + json.dumps(result))
        return result
    finally:
        nv.nvmlShutdown()


def verify_gpu(gpu):
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) == gpu and gpu in [0, 1, 2]
    assert os.environ['XLA_FLAGS'] == FLAGS and os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'
    from experiments.cis5180_16k.runtime import verify_gpu as check
    return check(gpu)


def verify_frozen(root):
    manifest = read(Path(root) / 'manifest.json')
    for name, expected in manifest['sources'].items():
        assert digest(ROOT / name) == expected, 'Ablation source changed: ' + name
    for name, expected in manifest['configs'].items():
        assert digest(ROOT / name) == expected, 'Ablation config changed: ' + name
    assert digest(ROOT / 'docs/experiments/CIS5180_CVAE_ablation_protocol.md') == manifest['protocol_sha256']
    for name, expected in read(Path(root) / 'preservation_before.json').items():
        assert digest(ROOT / name) == expected, 'Protected original changed: ' + name
    return manifest


def stage_status(directory, **values):
    path = Path(directory) / 'worker_status.json'
    old = read(path) if path.exists() else {}
    old.update(values, pid=os.getpid(), heartbeat_UTC=utc())
    atomic(path, old)


def run_dir(root, seed):
    return Path(root) / 'E2_deterministic_pcn' / f'CIS5180_det_pcn_seed{seed}'
