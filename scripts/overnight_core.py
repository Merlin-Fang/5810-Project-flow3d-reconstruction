"""Isolated overnight data, state, monitoring and evaluation helpers.

No existing model/trainer/dataset implementation is changed. Importing this
module does not import JAX or load data; the allowlist is installed first.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
HIST=ROOT/'runs/E4b_coarse_conditioning_20261104_223106_643630'
E4C=ROOT/'runs/E4c_visual_audit_20261105_045418_774126'
NAMES={'C0':'C0_global','C1':'C1_observed','C2':'C2_predicted','C3':'C3_hybrid'}
PYTHON='/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python'


def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    def default(x):
        if isinstance(x,Path):return str(x)
        if hasattr(x,'tolist'):return x.tolist()
        raise TypeError(type(x))
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(v,default=default,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def digest(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def file_hash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def install_data_allowlist():
    """Explicit train/val files only. Forbid all discovery and all data writes."""
    root=ROOT/'data';resolved=root.resolve();prepared=root/'pcn/processed/cars_official_v1'
    names=['manifest.json']+[f'{s}_{k}{ext}' for s in ['train','val'] for k,ext in
        [('complete','.npy'),('partial','.npy'),('offsets','.npy'),('pairs','.json'),('ids','.json')]]
    allowed={str((prepared/n).resolve()) for n in names};blocked=[]
    def guard(event,args):
        if event not in ['open','os.listdir','os.scandir','glob.glob','glob.glob/2']:return
        if not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).absolute();q=p.resolve()
        if not (p.is_relative_to(root) or q.is_relative_to(resolved)):return
        bad=event!='open' or str(q) not in allowed
        if event=='open' and len(args)>1 and isinstance(args[1],str):bad |= any(c in args[1] for c in 'wax+')
        if bad:
            blocked.append(dict(event=event,path=str(p),resolved=str(q)))
            raise PermissionError('Overnight data allowlist forbids this open/discovery/write')
    sys.addaudithook(guard)
    return blocked


def proc_identity(pid):
    try:
        raw=Path(f'/proc/{pid}/stat').read_text();tail=raw[raw.rfind(')')+2:].split()
        return dict(pid=int(pid),state=tail[0],start_ticks=tail[19],pgid=int(tail[2]),
                    command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None


class Runtime:
    def __init__(self,out,run,gpu,job,*,seconds=None):
        self.out,self.run,self.gpu,self.job=Path(out),Path(run),gpu,job
        self.stop=False;self.closed=False;self.lock=threading.Lock()
        self.local_deadline=time.monotonic()+seconds if seconds else float('inf')
        self.global_deadline=read(self.out/'window.json')['graceful_stop_monotonic']
        self.state=dict(job=job,pid=os.getpid(),physical_gpu=gpu,phase='startup',phase_started_monotonic=time.monotonic(),
                        optimizer_step=None,cumulative_samples=None,last_success_monotonic=None,last_success_utc=None,
                        last_checkpoint=None,last_validation=None,error=None,status='RUNNING',created_utc=utc(),
                        identity=proc_identity(os.getpid()))
        def stop_handler(signum,frame):self.stop=True
        signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
        self.thread=threading.Thread(target=self._heartbeat,daemon=True);self.thread.start()
    def _heartbeat(self):
        while not self.closed:
            with self.lock:v=dict(self.state)
            v.update(heartbeat_utc=utc(),heartbeat_monotonic=time.monotonic(),graceful_stop_requested=self.should_stop())
            write(self.run/'heartbeat.json',v);time.sleep(2)
    def set(self,phase=None,**fields):
        with self.lock:
            if phase is not None and phase!=self.state['phase']:
                self.state.update(phase=phase,phase_started_monotonic=time.monotonic())
            self.state.update(fields)
    def success(self,**fields):self.set(last_success_monotonic=time.monotonic(),last_success_utc=utc(),**fields)
    def should_stop(self):return self.stop or time.monotonic()>=min(self.local_deadline,self.global_deadline)
    def close(self,status,error=None):
        self.set(phase='finished',status=status,error=error);self.closed=True;self.thread.join(timeout=3)
        write(self.run/'heartbeat.json',dict(self.state,heartbeat_utc=utc(),heartbeat_monotonic=time.monotonic()))


def config(arm):
    from ml_collections import ConfigDict
    return ConfigDict(read(HIST/NAMES[arm]/'config.json'))


def verify_gpu(gpu):
    """Check actual NVML process placement, not just CUDA_VISIBLE_DEVICES."""
    import pynvml as nv
    nv.nvmlInit()
    try:
        locations=[];devices=[]
        for i in range(nv.nvmlDeviceGetCount()):
            h=nv.nvmlDeviceGetHandleByIndex(i)
            if any(p.pid==os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(h)):locations.append(i)
            devices.append(dict(index=i,uuid=str(nv.nvmlDeviceGetUUID(h))))
        assert locations==[gpu],f'Wrong GPU: PID is active on {locations}, expected {gpu}'
        return dict(physical_gpu=gpu,uuid=devices[gpu]['uuid'],PID_locations=locations)
    finally:nv.nvmlShutdown()


class PairCache:
    """Recover all epoch orders and reuse the complete 45,416-pair frozen cache.

    Cache row order is epoch0's permutation, never a new observation ordering.
    Data progression is a pure function of cumulative pair presentations.
    """
    def __init__(self):
        import numpy as np
        from data_processing.splits import stable_rng
        self.np=np;self.stable_rng=stable_rng;self.orders={}
        prepared=ROOT/'data/pcn/processed/cars_official_v1'
        self.train_ids=read(prepared/'train_ids.json');self.val_ids=read(prepared/'val_ids.json')
        pp=read(prepared/'train_pairs.json');self.pairs=[(r['object_id'],int(r['view'])) for r in pp]
        old=[tuple(p) for p in read(HIST/'training_pairs.json')];self.n=len(self.pairs)
        assert self.n==45416 and len(set(self.pairs))==45416 and len(old)==48000
        lookup={p:i for i,p in enumerate(old[:self.n])};assert len(lookup)==self.n
        self.cache_rows=np.array([lookup[p] for p in self.pairs],np.int32)
        original=[self.pairs[i] for i in self.source_rows(0,48000)]
        assert original==old,'original complete 48K pair order must reproduce'
        self.train={k:np.load(HIST/'cache'/f'train_{k}.npy',mmap_mode='r') for k in
                    ['g','observed','mask','radii','target_rows','whole','observation_lengths']}
        self.val={k:np.load(HIST/'cache'/f'val_{k}.npy',mmap_mode='r') for k in ['g','observed','mask','target_rows','whole']}
        self.targets={s:np.load(HIST/'cache'/f'{s}_gt512.npy',mmap_mode='r') for s in ['train','val']}
        self.frozen_files=[HIST/'cache'/f'{s}_{k}.npy' for s,keys in
             [('train',['g','observed','mask','radii','target_rows','whole','observation_lengths','gt512']),
              ('val',['g','observed','mask','target_rows','whole','gt512'])] for k in keys]
        self.frozen_stats={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in self.frozen_files}
        rows={obj:i for i,obj in enumerate(self.train_ids)}
        expected=np.array([rows[obj] for obj,_ in old[:self.n]])
        np.testing.assert_array_equal(self.train['target_rows'][:self.n],expected)
        assert self.targets['train'].shape==(5677,512,3) and self.targets['val'].shape==(100,512,3)
        assert self.val_ids==read(HIST/'cohorts.json')['validation_ids']
        self.data=None
        self.assert_frozen()
    def assert_frozen(self):
        for p,expected in self.frozen_stats.items():
            s=Path(p).stat();assert (s.st_size,s.st_mtime_ns)==expected,'frozen cache changed: '+p
        assert all(not a.flags.writeable for d in [self.train,self.val,self.targets] for a in d.values())
    def source_rows(self,start,count):
        np=self.np;positions=np.arange(start,start+count);result=np.empty(count,np.int32)
        for epoch in np.unique(positions//self.n):
            ep=int(epoch)
            if ep not in self.orders:self.orders[ep]=self.stable_rng(0,'epoch_order',ep).permutation(self.n).astype(np.int32)
            take=positions//self.n==ep;result[take]=self.orders[ep][positions[take]%self.n]
        return result
    def indices(self,start,count):return self.cache_rows[self.source_rows(start,count)]
    def batch(self,start,count,arm='C0'):
        np=self.np;ii=self.indices(start,count);d=self.train
        g,o,mask=(np.asarray(d[k][ii]) for k in ['g','observed','mask'])
        w=np.asarray(d['whole'][ii]) if arm in ['C2','C3'] else np.zeros_like(o)
        y=np.asarray(self.targets['train'][d['target_rows'][ii]])
        return g,o,mask,w,y
    def validation(self,i):
        np=self.np;d=self.val
        return tuple(np.asarray(d[k][i:i+1]) for k in ['g','observed','mask','whole'])
    def dataset(self,train=False):
        from data_processing.dataset import PointCloudDataset
        if self.data is None or (train and 'train' not in self.data.ids):
            self.data=PointCloudDataset(ROOT/'data/pcn/processed/cars_official_v1',splits=('train','val') if train else ('val',))
        return self.data


def hash_module(m):
    from src.flow3d.data.coarse_conditioning import module_hash
    return module_hash(m)


def restore_full(m,opt,checkpoint):
    import orbax.checkpoint as ocp
    from flax import nnx
    path=Path(checkpoint);path=path if path.name=='default' else path/'default'
    target={'model':nnx.state(m),'optimizer':nnx.state(opt)};cp=ocp.PyTreeCheckpointer()
    try:
        state=cp.restore(path.resolve(),args=ocp.args.PyTreeRestore(item=target,partial_restore=True,
              restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
        nnx.update(m,state['model']);nnx.update(opt,state['optimizer'])
    finally:cp.close()
    return m,opt


def optimizer_counts(opt):
    import jax
    import numpy as np
    from flax import nnx
    return {str(p):int(np.asarray(x)) for p,x in jax.tree_util.tree_flatten_with_path(nnx.state(opt))[0]
            if np.asarray(x).ndim==0 and ("'count'" in str(p) or "'step'" in str(p))}


def custom_optimizer(m,*,horizon,peak=5e-5,end=5e-6,warmup=500,initial=1e-5):
    import optax
    from flax import nnx
    schedule=optax.warmup_cosine_decay_schedule(init_value=initial,peak_value=peak,warmup_steps=warmup,
                                               decay_steps=horizon,end_value=end)
    return nnx.Optimizer(m,optax.chain(optax.clip_by_global_norm(1.),optax.adam(schedule)),wrt=nnx.Param),schedule


def save_checkpoint(m,opt,run,metadata,*,verify_factory=None):
    import jax
    import orbax.checkpoint as ocp
    from flax import nnx
    import numpy as np
    run=Path(run);assert run.resolve().is_relative_to(ROOT/'runs') and 'overnight_E4LR_E5_' in str(run)
    count=int(opt.step[...]);dest=run/'checkpoints'/f'update_{count:08d}'
    counts=optimizer_counts(opt);assert counts and all(v==count for v in counts.values()),'optimizer counters diverged'
    for x in jax.tree.leaves((nnx.state(m),nnx.state(opt))):
        if not jax.dtypes.issubdtype(x.dtype,jax.dtypes.prng_key):
            a=np.asarray(x)
            if a.dtype.kind in 'fc':assert np.isfinite(a).all(),'nonfinite model/optimizer state cannot be checkpointed'
    if (dest/'receipt.json').exists():
        receipt=read(dest/'receipt.json');assert receipt['model_sha256']==hash_module(m);return receipt
    assert not dest.exists(),f'Incomplete checkpoint retained for investigation: {dest}'
    dest.mkdir(parents=True);jax.block_until_ready((nnx.state(m),nnx.state(opt)))
    mh,oh=hash_module(m),hash_module(opt);start=time.perf_counter();cp=ocp.PyTreeCheckpointer()
    try:cp.save((dest/'default').resolve(),{'model':nnx.state(m),'optimizer':nnx.state(opt)})
    finally:cp.close()
    receipt=dict(metadata,checkpoint=str(dest),optimizer_step=count,optimizer_counts=optimizer_counts(opt),
                 model_sha256=mh,optimizer_sha256=oh,saved_utc=utc(),save_seconds=time.perf_counter()-start,
                 round_trip_verified=False)
    if verify_factory is not None:
        mm,oo=verify_factory();restore_full(mm,oo,dest)
        assert hash_module(mm)==mh and hash_module(oo)==oh
        receipt['round_trip_verified']=True
    write(dest/'receipt.json',receipt);write(run/'latest_checkpoint.json',receipt)
    return receipt


def lr_audit(schedule,steps):
    return [dict(optimizer_count=int(i),next_update_LR=float(schedule(i)),
                 preceding_update_LR=float(schedule(max(i-1,0)))) for i in steps]


def update_evidence(before,m,grad=None):
    import jax
    import numpy as np
    from flax import nnx
    now={str(p):np.asarray(x) for p,x in jax.tree_util.tree_flatten_with_path(nnx.state(m,nnx.Param))[0]}
    gradients={str(p):float(np.linalg.norm(np.asarray(x))) for p,x in jax.tree_util.tree_flatten_with_path(grad)[0]} if grad is not None else {}
    return [dict(path=p,delta_l2=float(np.linalg.norm(x-before[p])),max_abs=float(np.max(abs(x-before[p]))),
                 gradient_l2=gradients.get(p)) for p,x in now.items()]


def copy_parameters(m):
    import jax
    import numpy as np
    from flax import nnx
    return {str(p):np.asarray(x).copy() for p,x in jax.tree_util.tree_flatten_with_path(nnx.state(m,nnx.Param))[0]}


def evaluate(cache,predict,run,tag,cumulative_samples,*,target=None,existing=None,runtime=None,kind='FM',multinoise=True):
    """Unchanged 100-car validation semantics, plus surface/noise diagnostics.

    `predict(i,key)` has no GT arguments. Oracle callers explicitly construct
    their authorized coarse input outside this shared evaluator.
    """
    import jax
    import numpy as np
    from scipy.spatial import cKDTree
    from src.flow3d.evaluation.evaluate import evaluation_key
    from src.flow3d.evaluation.e4 import cloud_metrics,summarize
    from src.flow3d.evaluation.metrics import chamfer_distance
    data=cache.dataset();out=Path(run)/'evaluation'/tag
    if (out/'completion.json').exists():return read(out/'summary.json')
    out.mkdir(parents=True,exist_ok=True);records=[];clouds=[];inference=[];c=config('C0')
    if runtime:runtime.set('validation',validation_tag=tag)
    for i,obj in enumerate(cache.val_ids):
        key=evaluation_key(c,obj,i);t0=time.perf_counter()
        p=np.asarray(existing[i]) if existing is not None else np.asarray(predict(i,key))
        inference.append(time.perf_counter()-t0);assert p.ndim==2 and p.shape[1]==3 and np.isfinite(p).all()
        full=data.ground_truth('val',obj);partial=data.example('val',obj,view=0).observation
        reference=cache.targets['val'][i] if target is None else target[i]
        row=cloud_metrics(p,reference,full,partial);dist=cKDTree(full).query(p)[0]
        row.update(object_id=obj,validation_index=i,generation_key=np.asarray(jax.random.key_data(key)),
                   surface_distance_p90=float(np.quantile(dist,.9)),off_surface_fraction_002=float(np.mean(dist>.02)),
                   full_GT_coverage_004=float(np.mean(cKDTree(p).query(full)[0]<=.04)),
                   L_over_W_abs_error=abs(row['L_over_W']-row['GT_L_over_W']),
                   H_over_L_abs_error=abs(row['H_over_L']-row['GT_H_over_L']))
        records.append(row);clouds.append(p)
        if runtime:runtime.set(validation_completed=i+1)
    np.save(out/'validation_predictions.npy',np.array(clouds));write(out/'validation_ids.json',cache.val_ids)
    write(out/'per_object_metrics.json',records);summary=dict(status='COMPLETE',tag=tag,kind=kind,objects=100,
          cumulative_samples=cumulative_samples,prediction_points=len(clouds[0]),reference_points=512 if target is None else target.shape[1],
          metrics=summarize(records),inference_seconds=dict(mean_excluding_first=float(np.mean(inference[1:])),
          first_call=float(inference[0]),includes_compile_on_first=True),coordinates='native XYZ',view=0,
          evaluation_CD='half sum Euclidean NN means; CD-L2 half sum squared NN means',created_utc=utc())
    summary['shape_correlations']={k:float(np.corrcoef([r[k] for r in records],[r['GT_'+k] for r in records])[0,1])
                                  for k in ['L_over_W','H_over_L']}
    noise=[]
    if kind=='FM' and multinoise and predict is not None:
        selection=read(E4C/'selection.json');outclouds=[]
        for i in selection['noise_indices']:
            ps=[clouds[i]];rows=[records[i]]
            for seed in [2027,2028]:
                key=evaluation_key(c,cache.val_ids[i],i,seed=seed);p=np.asarray(predict(i,key));ps.append(p)
                rows.append(cloud_metrics(p,cache.targets['val'][i],data.ground_truth('val',cache.val_ids[i]),data.example('val',cache.val_ids[i]).observation))
            distances=[chamfer_distance(ps[a],ps[b])['chamfer_l1'] for a in range(3) for b in range(a+1,3)]
            noise.append(dict(object_id=cache.val_ids[i],base_seeds=[2026,2027,2028],within_noise_pair_CD=distances,
                         metrics=rows));outclouds.append(ps)
        np.save(out/'multinoise_predictions.npy',np.array(outclouds));write(out/'multinoise_metrics.json',noise)
    write(out/'summary.json',summary);write(out/'completion.json',dict(status='COMPLETE',samples=cumulative_samples,created_utc=utc()))
    if runtime:runtime.set(last_validation=str(out/'summary.json'))
    return summary


def dataset_association_audit(cache):
    import numpy as np
    data=cache.dataset(train=True);audit=[]
    for split,rows in [('train',[0,36,76,5676]),('val',[0,49,99])]:
        ix=np.load(HIST/'cache'/f'{split}_gt512_indices.npy',mmap_mode='r')
        for row in rows:
            obj=data.ids[split][row];gt=data.ground_truth(split,obj)
            np.testing.assert_array_equal(cache.targets[split][row],gt[ix[row]])
            ex=data.example(split,obj,view=0)
            assert ex.target.shape==(16384,3) and ex.observation.shape[1]==3 and len(ex.observation)<=2048
            audit.append(dict(split=split,object_id=obj,target_row=row,FPS512_matches_native_GT_indices=True,
                              observation_points=len(ex.observation),view=0))
    return audit
