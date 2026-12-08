"""Standard-library control helpers; status never initializes JAX."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ACTIVE=ROOT/'runs/CIS5180_final_active.json'
FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_enable_scatter_determinism_expander=true --xla_gpu_enable_triton_gemm=false'
PYTHON='/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python'

def read(path):return json.loads(Path(path).read_text())
def json_value(value):
    # Checkpoint receipts can still contain NumPy RNG arrays/scalars in memory.
    # Preserve their exact values while keeping NaN rejection enabled.
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,Path):return str(value)
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False,default=json_value);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def utc():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def launch_hashes():
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'experiments/cis5180_final').glob('*.py'))}
def verify_launch_sources(root):
    # A documented orchestration-only repair need not rewrite immutable training
    # configs or invalidate their checkpoint hashes. Validate the new runtime
    # separately while retaining the original initialization/config lineage.
    root=Path(root);original=read(root/'manifest.json')['launch_source_hashes']
    revision=root/'runtime_revision.json'
    if revision.exists():
        declared=read(revision);assert declared['original_launch_source_hashes']==original,'Revision lineage mismatch'
        expected=declared['runtime_launch_source_hashes']
    else:expected=original
    assert launch_hashes()==expected,'Launcher source mismatch'
    return original
def identity(pid):
    try:
        p=Path(f'/proc/{int(pid)}');fields=(p/'stat').read_text().split(') ',1)[1].split()
        if p.stat().st_uid!=os.getuid() or fields[0]=='Z':return None
        return dict(pid=int(pid),start_ticks=fields[19],command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None
def alive(record):
    actual=identity(record.get('pid',0)) if record else None
    return bool(actual and actual['start_ticks']==record.get('start_ticks'))
def root_path(value=None):return Path(value).resolve() if value else Path(read(ACTIVE)['root'])
