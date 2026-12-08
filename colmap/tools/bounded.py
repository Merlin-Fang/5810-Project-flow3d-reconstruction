"""Foreground process-group runner with two-CPU affinity and sampled budgets.

RSS and GPU memory are monitored targets, NOT kernel memory limits. Only the
new session created here is signalled. GNU timeout adds an independent deadline.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

import psutil
import pynvml

GIB = 1024**3
_NVML_READY = False


def gpu_snapshot(uuid):
    global _NVML_READY
    if not _NVML_READY:
        pynvml.nvmlInit()
        _NVML_READY = True
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
    return [(p.pid, p.usedGpuMemory / 1024**2)
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]


def run(command, output, seconds=900, gpu=None, address_limit=False, env=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if not 1 <= seconds <= 900:
        raise ValueError("Stage timeout must be 1..900 seconds")
    cpus = sorted(os.sched_getaffinity(0))[:2]
    child_env = os.environ.copy()
    child_env.update({k: "2" for k in (
        "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS")})
    child_env.update(PYTHONDONTWRITEBYTECODE="1", QT_QPA_PLATFORM="offscreen",
                     CUDA_DEVICE_ORDER="PCI_BUS_ID")
    # Do not inherit unrelated research-environment CUDA libraries.
    child_env.pop("LD_LIBRARY_PATH", None)
    child_env["CUDA_VISIBLE_DEVICES"] = gpu or ""
    if env:
        child_env.update(env)
    if gpu:
        # Utilization is averaged over a recent window, including our PREVIOUS
        # finished stage. Permit a bounded cooldown, never another compute PID.
        cooldown_end = time.monotonic() + 10
        while True:
            occupancy = subprocess.run([
                "nvidia-smi", "--id=" + gpu,
                "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True)
            used, utilization = map(float, occupancy.stdout.strip().split(','))
            if gpu_snapshot(gpu):
                raise RuntimeError("Selected GPU has compute processes; no oversubscription")
            if used <= 256 and utilization <= 5:
                break
            if time.monotonic() >= cooldown_end:
                raise RuntimeError("Selected GPU did not become idle within 10 seconds")
            time.sleep(0.5)

    def limits():
        os.sched_setaffinity(0, cpus)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (seconds * 2, seconds * 2 + 2))
        if address_limit:
            resource.setrlimit(resource.RLIMIT_AS, (8 * GIB, 8 * GIB))

    timed = ["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s",
             f"{seconds}s", "/usr/bin/time", "-v", "-o",
             str((output / "time.txt").resolve()), *map(str, command)]
    receipt = dict(command=list(map(str, command)), timeout_seconds=seconds,
                   cpu_affinity=cpus, gpu_uuid=gpu,
                   hard_limits=dict(cpu_affinity=cpus, cpu_seconds=seconds * 2,
                                    wall_seconds=seconds, kill_grace_seconds=5,
                                    address_space_bytes=8 * GIB if address_limit else None),
                   monitored_limits=dict(tree_rss_bytes=8 * GIB, gpu_mib=4096),
                   sample_interval_seconds=0.05, gpu_monitor="NVML" if gpu else None,
                   started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   peak_tree_rss_bytes=0, peak_gpu_mib=0 if gpu else None,
                   environment={k:child_env[k] for k in child_env if k.endswith("NUM_THREADS") or k in ("CUDA_VISIBLE_DEVICES", "QT_QPA_PLATFORM")})
    (output / "command.json").write_text(json.dumps(receipt, indent=2) + "\n")
    start = time.monotonic()
    proc = None
    reason = None
    def stop():
        if proc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            # A child could ignore TERM even if the group leader exits first.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    previous_handler = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Resource runner received SIGTERM")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (output / "stdout.log").open("x") as stdout, (output / "stderr.log").open("x") as stderr, (output / "resources.jsonl").open("x") as samples:
            proc = subprocess.Popen(timed, stdout=stdout, stderr=stderr,
                                    env=child_env, start_new_session=True, preexec_fn=limits)
            receipt['process_group_id'] = proc.pid
            root = psutil.Process(proc.pid)
            while proc.poll() is None:
                children = [root]
                try:
                    children += root.children(recursive=True)
                except psutil.NoSuchProcess:
                    pass
                rss, own_pids = 0, set()
                for child in children:
                    try:
                        if child.uids().real != os.getuid():
                            raise RuntimeError("Unexpected process owner")
                        own_pids.add(child.pid)
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                gpu_mib = None
                if gpu:
                    rows = gpu_snapshot(gpu)
                    gpu_mib = sum(m for pid, m in rows if pid in own_pids)
                    receipt["peak_gpu_mib"] = max(receipt["peak_gpu_mib"], gpu_mib)
                    if any(pid not in own_pids for pid, _ in rows):
                        reason = "Another compute process appeared on selected GPU"
                    elif gpu_mib > 4096:
                        reason = "GPU memory target exceeded"
                receipt["peak_tree_rss_bytes"] = max(receipt["peak_tree_rss_bytes"], rss)
                samples.write(json.dumps(dict(seconds=time.monotonic()-start, rss_bytes=rss, gpu_mib=gpu_mib, own_pids=sorted(own_pids))) + "\n")
                samples.flush()
                if rss > 8 * GIB:
                    reason = "Host RSS target exceeded"
                if time.monotonic() - start > seconds:
                    reason = "Wall deadline reached"
                if reason:
                    stop()
                    break
                time.sleep(0.05)
            receipt["returncode"] = proc.wait()
    except BaseException as exc:
        reason = repr(exc)
        stop()
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        time_file = output / 'time.txt'
        if time_file.exists():
            for line in time_file.read_text().splitlines():
                if 'Maximum resident set size (kbytes):' in line:
                    receipt['child_max_rss_bytes'] = int(line.rsplit(':',1)[-1]) * 1024
        receipt.update(runtime_seconds=time.monotonic()-start, stop_reason=reason)
        (output / "usage.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k:receipt[k] for k in ("runtime_seconds", "returncode", "peak_tree_rss_bytes", "peak_gpu_mib", "stop_reason")}), flush=True)
    if receipt["returncode"] or reason:
        raise RuntimeError(f"Stage failed: {output}; returncode={receipt['returncode']}; {reason}")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--gpu", help="Authorized GPU UUID; refuses occupied GPUs")
    parser.add_argument("--address-limit", action="store_true", help="8 GiB RLIMIT_AS for non-CUDA setup only")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command is required after --")
    run(command, args.output, args.seconds, args.gpu, args.address_limit)
