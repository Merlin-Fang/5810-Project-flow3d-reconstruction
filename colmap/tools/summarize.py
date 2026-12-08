"""Collect immutable run receipts into new JSON and CSV review tables."""
import argparse
import csv
import json
from pathlib import Path
import subprocess


def footprint(path):
    return int(subprocess.check_output(['du','-s','-B1',str(path)],text=True).split()[0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    stages=[];models=[];runs=[]
    for folder in sorted(args.runs.iterdir()):
        if not (folder/'config.json').exists():continue
        config=json.loads((folder/'config.json').read_text())
        status=json.loads((folder/'status.json').read_text())
        receipts=[]
        for stage in sorted((folder/'stages').iterdir()):
            if not (stage/'usage.json').exists():continue
            receipt=json.loads((stage/'usage.json').read_text());receipts.append(receipt)
            time_text=(stage/'time.txt').read_text()
            child_rss=next((int(l.rsplit(':',1)[-1])*1024 for l in time_text.splitlines() if 'Maximum resident set size' in l),0)
            gpu=receipt['peak_gpu_mib']
            if gpu==0 and stage.name in ('extraction','matching'):
                gpu=None  # Short original smoke run escaped the slower sampler.
            stages.append(dict(run=folder.name,stage=stage.name,
                runtime_seconds=receipt['runtime_seconds'],
                peak_host_bytes=max(receipt['peak_tree_rss_bytes'],child_rss),
                child_max_rss_bytes=child_rss,peak_gpu_mib=gpu,
                sample_interval_seconds=receipt['sample_interval_seconds'],
                returncode=receipt.get('returncode'),stop_reason=receipt.get('stop_reason')))
        summary_path=folder/'inspection/summary.json'
        summary=json.loads(summary_path.read_text()) if summary_path.exists() else None
        if summary:
            for model in summary['models']:
                models.append(dict(run=folder.name,resolution=config['resolution'],features=config['features'],**model))
        current=[s for s in stages if s['run']==folder.name]
        runs.append(dict(run=folder.name,status=status['status'],
            resolution=config['resolution'],features=config['features'],
            input_images=len(config['image_manifest']),
            registered_unique_images=summary['registered_unique_images'] if summary else None,
            components=summary['components'] if summary else None,
            reconstruction_points=sum(m['points3D'] for m in summary['models']) if summary else None,
            disk_allocated_bytes=footprint(folder),
            stage_runtime_seconds={s['stage']:s['runtime_seconds'] for s in current},
            peak_host_bytes=max((s['peak_host_bytes'] for s in current),default=0),
            peak_gpu_mib=max((s['peak_gpu_mib'] for s in current if s['peak_gpu_mib'] is not None),default=None)))
    (args.output/'summary.json').write_text(json.dumps(dict(runs=runs,models=models,stages=stages),indent=2)+'\n')
    for name,rows in [('runs',runs),('components',models),('stage_resources',stages)]:
        with (args.output/(name+'.csv')).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    print(json.dumps(runs,indent=2))


if __name__=='__main__':main()
