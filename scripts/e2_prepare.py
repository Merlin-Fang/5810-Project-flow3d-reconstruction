"""Explicit E2 train/validation index preparation and locality diagnostics; no FM training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def locality(points,refs,candidates,draws=64,seed=0,counts=None):
    import numpy as np
    rng=np.random.default_rng(seed)
    frequency=np.zeros(len(points),dtype=np.int64)
    radii=[];distances=[];overlaps=[];coverage={}
    for draw in range(draws):
        indices=[]
        for region in rng.choice(64,8,replace=False):
            valid=candidates[region,:counts[region]] if counts is not None else candidates[region]
            patch=rng.choice(valid,256,replace=False)
            d=np.linalg.norm(points[patch]-points[refs[region]],axis=-1)
            radii.append(float(d.max()));distances.extend(d.tolist());indices.extend(patch.tolist())
        frequency+=np.bincount(indices,minlength=len(points))
        overlaps.append(1-len(np.unique(indices))/len(indices))
        if draw+1 in (1,8,32,64):coverage[str(draw+1)]=float(np.mean(frequency>0))
    random_center=points[refs[0]]
    random_distance=float(np.linalg.norm(points[rng.choice(len(points),4096)]-random_center,axis=-1).mean())
    return dict(mean_patch_radius=float(np.mean(radii)),p95_patch_radius=float(np.quantile(radii,.95)),
                mean_point_to_patch_center=float(np.mean(distances)),
                random_whole_cloud_point_to_center=random_distance,
                compactness_ratio_to_random=float(np.mean(distances))/random_distance,
                mean_within_update_overlap_fraction=float(np.mean(overlaps)),
                selection_frequency_quantiles=np.quantile(frequency,[0,.05,.5,.95,1]).tolist(),
                selection_frequency_cv=float(frequency.std()/frequency.mean()),coverage_by_draws=coverage,
                candidate_union_coverage=float(len(np.unique(candidates))/len(points)))


def patch_picture(points,refs,candidates,path,counts=None):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng=np.random.default_rng(0);q=rng.choice(64,8,replace=False)
    fig=plt.figure(figsize=(12,5))
    extent=float(abs(points).max())*1.05
    for index,(el,az) in enumerate([(25,45),(15,135)],1):
        ax=fig.add_subplot(1,2,index,projection='3d')
        ax.scatter(*points.T,s=.15,c='lightgray',alpha=.2)
        for color,region in zip(plt.cm.tab10.colors,q):
            valid=candidates[region,:counts[region]] if counts is not None else candidates[region]
            local=points[rng.choice(valid,256,replace=False)]
            ax.scatter(*local.T,s=2,color=color)
            ax.scatter(*points[refs[region]],s=30,color=color,marker='x')
        ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent))
        ax.view_init(el,az,vertical_axis='y');ax.set_box_aspect((1,1,1))
    fig.suptitle('Eight stochastic local GT patches; 256 unchanged GT points per patch')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['probe','cache'])
    parser.add_argument('--candidates',type=int,choices=[512,768,1024],default=768)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    import numpy as np
    from configs.car_fm_e2_standard import get_config
    from data_processing import PointCloudDataset
    from data_processing.dataset import protect_official_test_split
    from src.flow3d.data.patch_sampling import reference_metadata,PatchCache
    c=get_config();c.patch.candidates=args.candidates
    protect_official_test_split(c.data_root)
    dataset=PointCloudDataset.build(c)
    output=ROOT/'runs/e2_shared';output.mkdir(parents=True,exist_ok=True)
    if args.command=='probe':
        output=output/f'locality_probe_{args.candidates}_v2'
        output.mkdir(exist_ok=False)
        report=[]
        for index in np.linspace(0,len(dataset.train_ids)-1,8,dtype=int):
            obj=dataset.train_ids[index];points=dataset.ground_truth('train',obj)
            refs,neighbors,stats=reference_metadata(points,args.candidates)
            measurements=locality(points,refs,neighbors,counts=stats['candidate_counts'])
            report.append({'object_id':obj,**stats,**measurements})
            print(json.dumps(report[-1]),flush=True)
        (output/f'locality_probe_{args.candidates}.json').write_text(json.dumps(report,indent=2)+'\n')
        for row in report[:3]:
            points=dataset.ground_truth('train',row['object_id'])
            refs,neighbors,stats=reference_metadata(points,args.candidates)
            patch_picture(points,refs,neighbors,output/f'patches_{args.candidates}_{row["object_id"].split("/")[-1]}.png',counts=stats['candidate_counts'])
        return
    cache=PatchCache(c,dataset,create=True)
    entries=[(split,obj) for split in ('train','val') for obj in dataset.ids[split]]
    started=time.perf_counter()
    def prepare(pair):
        split,obj=pair;path=cache.entry_path(split,obj)
        if path.exists():
            with np.load(path,allow_pickle=False) as z:return json.loads(str(z['statistics']))
        refs,indices,stats=reference_metadata(dataset.ground_truth(split,obj),args.candidates)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f,reference_indices=refs,candidate_indices=indices,
                                statistics=np.array(json.dumps(stats)))
        temporary.replace(path)
        return stats
    stats=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index,result in enumerate(pool.map(prepare,entries),1):
            stats.append(result)
            if index%500==0 or index==len(entries):print(f'Cached {index}/{len(entries)} objects',flush=True)
    summary=dict(cache_path=str(cache.path.resolve()),identity=cache.identity,candidates=args.candidates,
                 train_objects=len(dataset.train_ids),validation_objects=len(dataset.val_ids),
                 runtime_seconds=time.perf_counter()-started,
                 mean_candidate_union_coverage=float(np.mean([s['candidate_union_coverage'] for s in stats])),
                 minimum_candidate_union_coverage=min(s['candidate_union_coverage'] for s in stats),
                 mean_squared_point_to_center=float(np.mean([s['mean_squared_point_to_center'] for s in stats])),
                 complete=True,test_accessed=False)
    (cache.path/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
