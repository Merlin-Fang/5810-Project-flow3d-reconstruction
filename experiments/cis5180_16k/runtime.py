"""Read-only GPU gate and process-local resource measurement. Never signals jobs."""
import os,json,subprocess,time,threading


def gpu_entry():
    device=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if device not in ['2','3']:raise RuntimeError('Declare one available GPU2/3; no CPU fallback')
    if os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')!='false':raise RuntimeError('Set XLA_PYTHON_CLIENT_PREALLOCATE=false')
    gpu=int(device)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    row=next(line.split(', ') for line in rows.splitlines() if int(line.split(',')[0])==gpu)
    if int(row[-2])>256 or int(row[-1])!=0 or row[1] in apps:raise RuntimeError('Requested GPU is occupied; nothing launched')
    return dict(GPU=gpu,PID=os.getpid(),gpu_rows=rows,compute_apps=apps,XLA_FLAGS=os.environ.get('XLA_FLAGS',''),UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))


def verify_gpu(gpu):
    import jax,jax.numpy as jnp
    if jax.default_backend()!='gpu':raise RuntimeError('GPU backend required; refusing CPU fallback')
    jax.block_until_ready(jnp.ones(1)+1)
    import pynvml as nv
    nv.nvmlInit()
    try:
        actual=[i for i in range(nv.nvmlDeviceGetCount()) if any(p.pid==os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(i)))]
        assert actual==[gpu],actual
        return dict(device=str(jax.devices()[0]),actual_physical_gpu=actual,driver=nv.nvmlSystemGetDriverVersion())
    finally:nv.nvmlShutdown()


class PeakMemory:
    def __init__(self,gpu):self.gpu=gpu;self.peak=0;self.done=threading.Event()
    def __enter__(self):
        def poll():
            import pynvml as nv
            nv.nvmlInit()
            try:
                h=nv.nvmlDeviceGetHandleByIndex(self.gpu)
                while not self.done.is_set():
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(h):
                        if p.pid==os.getpid():self.peak=max(self.peak,int(p.usedGpuMemory))
                    self.done.wait(.2)
            finally:nv.nvmlShutdown()
        self.thread=threading.Thread(target=poll,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.done.set();self.thread.join()
