"""Phase 2 preflight; reuse the unchanged Phase 1 process-group watchdog."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

COLMAP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COLMAP_ROOT/'tools'))
from bounded import run as phase1_run

GPU = 'GPU-629bacc6-5fca-fb0f-4ec0-dbfe023e7e33'
PYTHON = '/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python'
COLMAP = COLMAP_ROOT/'envs/colmap-cuda/bin/colmap'


def preflight():
    disk = shutil.disk_usage(COLMAP_ROOT)
    memory = psutil.virtual_memory()
    gpu = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                          '--format=csv,noheader,nounits'], capture_output=True,text=True,timeout=5,check=True)
    try:
        quota=subprocess.run(['quota','-l','-v','-s'],capture_output=True,text=True,timeout=3)
        quota_record=dict(returncode=quota.returncode,stdout=quota.stdout,stderr=quota.stderr)
    except subprocess.TimeoutExpired:
        quota_record=dict(status='local quota query timed out after 3 seconds')
    snapshot=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                  free_disk_bytes=disk.free,available_host_memory_bytes=memory.available,
                  gpu_snapshot=gpu.stdout,quota=quota_record,
                  gpu_authorization='Use the calling stage configuration and current session authorization for the assigned GPU.',
                  targets=dict(host_rss_gib=8,gpu_vram_mib=4096,hard_memory_limit=False))
    if disk.free < 10*1024**3 or memory.available < 16*1024**3:
        raise RuntimeError('Insufficient disk or RAM headroom for the bounded Phase 2 job')
    return snapshot


def run(command, output, seconds=900, gpu=None, address_limit=False, env=None):
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    snapshot=preflight()
    with output.with_name(output.name+'_preflight.json').open('x') as f:
        json.dump(snapshot,f,indent=2);f.write('\n')
    child_env=dict(MPLCONFIGDIR=str((COLMAP_ROOT/'phase2/setup/matplotlib').resolve()))
    if env:child_env.update(env)
    return phase1_run(command,output,seconds,gpu,address_limit,child_env)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true')
    p.add_argument('--seconds',type=int,default=900);p.add_argument('--address-limit',action='store_true')
    p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    if not command:p.error('A command is required')
    run(command,a.output,a.seconds,GPU if a.gpu else None,a.address_limit)
