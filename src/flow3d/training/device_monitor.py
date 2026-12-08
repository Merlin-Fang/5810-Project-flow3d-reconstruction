"""Read-only E2 GPU watchdog; ordinary software power capping is recorded separately."""

import json
import os
from pathlib import Path
import signal
import threading
import time


class DeviceMonitor:
    def __init__(self,gpu,destination,*,interval=.5):
        import pynvml as nv
        self.nv=nv;nv.nvmlInit();self.handle=nv.nvmlDeviceGetHandleByIndex(int(gpu))
        self.path=Path(destination);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stop_reason=None;self.stopped=threading.Event();self.samples=[]
        self.phase='initialization';self.interval=interval
        processes=nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
        if any(p.pid!=os.getpid() for p in processes):raise RuntimeError('required GPU has another compute process')
        if nv.nvmlDeviceGetTemperature(self.handle,nv.NVML_TEMPERATURE_GPU)>65:raise RuntimeError('GPU exceeds the 65 C entry-temperature limit')
        self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()

    def _run(self):
        nv=self.nv;limited=None;unsafe=None
        with self.path.open('a',buffering=1) as stream:
            while not self.stopped.is_set():
                try:
                    now=time.monotonic();mask=nv.nvmlDeviceGetCurrentClocksThrottleReasons(self.handle)
                    temperature=nv.nvmlDeviceGetTemperature(self.handle,nv.NVML_TEMPERATURE_GPU)
                    memory=nv.nvmlDeviceGetMemoryInfo(self.handle);util=nv.nvmlDeviceGetUtilizationRates(self.handle)
                    power=nv.nvmlDeviceGetPowerUsage(self.handle)
                    processes=nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                    row=dict(monotonic_seconds=now,temperature_c=temperature,gpu_utilization_percent=util.gpu,
                             phase=self.phase,process_memory_used_bytes=sum(p.usedGpuMemory for p in processes if p.pid==os.getpid() and p.usedGpuMemory is not None),
                             memory_used_bytes=memory.used,memory_free_bytes=memory.free,power_w=power/1000,
                             sm_clock_mhz=nv.nvmlDeviceGetClockInfo(self.handle,nv.NVML_CLOCK_SM),
                             memory_clock_mhz=nv.nvmlDeviceGetClockInfo(self.handle,nv.NVML_CLOCK_MEM),
                             performance_state=nv.nvmlDeviceGetPerformanceState(self.handle),
                             clock_event_reasons=[name for bit,name in ((1,'gpu_idle'),(2,'applications_clock'),(4,'software_power_cap'),(8,'hardware_slowdown'),(16,'sync_boost'),(32,'software_thermal_slowdown'),(64,'hardware_thermal_slowdown'),(128,'hardware_power_brake'),(256,'display_clock')) if mask&bit],
                             active_clock_event_mask=mask,software_power_cap=bool(mask&4),severe_clock_event=bool(mask&(8|32|64|128)))
                    self.samples.append(row);stream.write(json.dumps(row)+'\n')
                    if mask&(8|32|64|128):
                        if limited is None:limited=now
                        if now-limited>=2:self.stop_reason='severe hardware/thermal/power-brake clock limiting persisted >=2 seconds'
                    else:limited=None
                    if temperature>=85:self.stop_reason='GPU reached conservative 85 C stop threshold'
                    if any(p.pid!=os.getpid() for p in processes):self.stop_reason='another compute process appeared on the selected GPU'
                    if self.stop_reason:
                        if unsafe is None:
                            unsafe=now
                            self.path.with_suffix('.stop.json').write_text(json.dumps(dict(reason=self.stop_reason,telemetry=row),indent=2)+'\n')
                        # Cooperative checks normally stop at the next update. Bound a stuck GPU call too.
                        if temperature>=88 or now-unsafe>=10:os.kill(os.getpid(),signal.SIGTERM)
                except Exception as exc:
                    self.stop_reason=f'GPU safety telemetry failed: {exc}'
                self.stopped.wait(self.interval)

    def check(self):
        if self.stop_reason:raise RuntimeError(self.stop_reason)

    def close(self):
        self.stopped.set();self.thread.join(timeout=3);self.nv.nvmlShutdown()

    def summary(self):
        if not self.samples:return {}
        measured=[r for r in self.samples if r['phase']=='measured']
        return dict(max_temperature_c=max(r['temperature_c'] for r in self.samples),
                    peak_process_memory_bytes=max(r['process_memory_used_bytes'] for r in self.samples),
                    max_power_w=max(r['power_w'] for r in self.samples),
                    mean_gpu_utilization_percent=sum(r['gpu_utilization_percent'] for r in self.samples)/len(self.samples),
                    measured_telemetry_samples=len(measured),
                    measured_mean_gpu_utilization_percent=sum(r['gpu_utilization_percent'] for r in measured)/len(measured) if measured else None,
                    measured_mean_power_w=sum(r['power_w'] for r in measured)/len(measured) if measured else None,
                    measured_sm_clock_range_mhz=[min(r['sm_clock_mhz'] for r in measured),max(r['sm_clock_mhz'] for r in measured)] if measured else None,
                    software_power_cap_seen=any(r['software_power_cap'] for r in self.samples),
                    severe_clock_event_seen=any(r['severe_clock_event'] for r in self.samples),samples=len(self.samples))
