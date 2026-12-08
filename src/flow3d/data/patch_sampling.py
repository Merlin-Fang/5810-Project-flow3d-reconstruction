"""Deterministic coverage references, compact neighborhood indices, stochastic targets."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from data_processing.splits import stable_rng


def fps_indices(points, n=64):
    points = np.asarray(points,dtype=np.float64)
    # Coordinate-based start/tie order makes reference coordinates invariant to GT row order.
    order = np.lexsort((points[:,2],points[:,1],points[:,0]))
    sorted_points = points[order]
    minimum = np.full(len(points),np.inf)
    chosen = np.empty(n,dtype=np.int32)
    current = 0
    for i in range(n):
        chosen[i] = current
        distance = np.square(sorted_points-sorted_points[current]).sum(axis=1)
        minimum = np.minimum(minimum,distance)
        current = int(np.argmax(minimum))
    return order[chosen].astype(np.uint16)


def reference_metadata(points, candidates=768):
    if points.shape != (16384,3) or not np.isfinite(points).all():
        raise ValueError('E2 requires an unchanged complete 16384-point cloud')
    started = time.perf_counter()
    refs = fps_indices(points)
    distances, indices = cKDTree(points).query(points[refs],k=candidates,workers=1)
    covered=np.zeros(len(points),dtype=bool);covered[indices.ravel()]=True
    missing=np.flatnonzero(~covered)
    nearest=cKDTree(points[refs]).query(points[missing])[1] if len(missing) else np.empty(0,dtype=int)
    rows=[np.concatenate((indices[i],missing[nearest==i])) for i in range(64)]
    counts=np.array([len(row) for row in rows],dtype=np.int32)
    padded=np.empty((64,int(counts.max())),dtype=np.uint16)
    all_distances=[];radius=[]
    for i,row in enumerate(rows):
        padded[i,:len(row)]=row;padded[i,len(row):]=row[0]
        d=np.linalg.norm(points[row]-points[refs[i]],axis=1)
        all_distances.extend(d.tolist());radius.append(float(d.max()))
    radius=np.asarray(radius)
    stats = dict(candidate_union_coverage=1.0,base_knn_union_coverage=float(covered.mean()),
                 added_uncovered_points=len(missing),candidate_counts=counts.tolist(),candidate_radius_per_region=radius.tolist(),
                 mean_candidate_radius=float(radius.mean()),p95_candidate_radius=float(np.quantile(radius,.95)),
                 mean_point_to_center=float(np.mean(all_distances)),mean_squared_point_to_center=float(np.square(all_distances).mean()),
                 max_candidate_radius=float(radius.max()),runtime_seconds=time.perf_counter()-started)
    return refs,padded,stats


def match_anchors(predicted, reference):
    if predicted.shape != (64,3) or reference.shape != (64,3):
        raise ValueError('anchor association requires two 64-by-3 clouds')
    rows,columns = linear_sum_assignment(cdist(predicted,reference,'sqeuclidean'))
    permutation = np.empty(64,dtype=np.uint8)
    permutation[rows] = columns
    if not np.array_equal(np.sort(permutation),np.arange(64)):
        raise ValueError('anchor matching must be one-to-one')
    return permutation


class PatchCache:
    def __init__(self,config,dataset,*,create=False):
        self.config,self.dataset = config,dataset
        self.manifest = dict(schema=2,algorithm='lexicographic_fps64_knn_plus_uncovered_nearest_region_v2',
                             n_anchors=64,candidates=int(config.patch.candidates),points=16384,
                             data_fingerprint=dataset.manifest['fingerprint'])
        self.identity = hashlib.sha256(json.dumps(self.manifest,sort_keys=True).encode()).hexdigest()
        self.path = Path(config.patch.cache_path) if config.patch.cache_path else Path(config.patch.cache_root)/self.identity[:20]
        if create:self.path.mkdir(parents=True,exist_ok=True)
        manifest_path=self.path/'manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text())!=self.manifest:raise ValueError('patch cache identity mismatch')
        elif create:manifest_path.write_text(json.dumps(self.manifest,indent=2)+'\n')
        else:raise FileNotFoundError('prepare E2 patch reference cache first')
        self.loaded = {}

    def entry_path(self,split,obj):
        if split not in {'train','val'}:raise ValueError('test split is forbidden')
        return self.path/split/f'{obj.split("/")[-1]}.npz'

    def get(self,split,obj):
        key=(split,obj)
        if key not in self.loaded:
            with np.load(self.entry_path(split,obj),allow_pickle=False) as z:
                refs=z['reference_indices'];neighbors=z['candidate_indices']
                stats=json.loads(str(z['statistics']))
                if refs.shape!=(64,) or neighbors.shape[0]!=64 or neighbors.shape[1]<self.config.patch.candidates:raise ValueError('invalid patch index cache')
                if len(stats['candidate_counts'])!=64 or min(stats['candidate_counts'])<256:raise ValueError('invalid candidate row lengths')
                self.loaded[key]=(refs,neighbors,stats)
        return self.loaded[key]

    def references(self,split,obj):
        return self.dataset.ground_truth(split,obj)[self.get(split,obj)[0]]


class PatchTrainingData:
    def __init__(self,config,dataset):
        self.config,self.dataset=config,dataset
        self.cache=PatchCache(config,dataset)
        completed=json.loads((self.cache.path/'complete.json').read_text())
        if not completed['complete'] or completed['identity']!=self.cache.identity:raise ValueError('incomplete patch metadata cache')
        root=Path(config.assignment_cache)
        self.manifest=json.loads((root/'manifest.json').read_text())
        if self.manifest['geometry_checkpoint_sha256']!=config.geometry_checkpoint_sha256 or self.manifest['patch_identity']!=self.cache.identity:
            raise ValueError('patch-query association cache is incompatible with frozen geometry')
        self.assignments=np.load(root/'train_assignments.npy',mmap_mode='r',allow_pickle=False)
        self.predicted_anchors=np.load(root/'train_anchors.npy',mmap_mode='r',allow_pickle=False)
        if self.assignments.shape!=(len(dataset.pairs['train']),64):raise ValueError('incomplete query association cache')
        if self.predicted_anchors.shape!=(len(dataset.pairs['train']),64,3) or not np.isfinite(self.predicted_anchors).all():raise ValueError('invalid cached predicted anchors')
        if not np.all(np.sort(self.assignments,axis=1)==np.arange(64)[None]):raise ValueError('query assignments are not all bijections')
        self.pair_rows={(p['object_id'],p['view']):i for i,p in enumerate(dataset.pairs['train'])}

    def sample(self,batch,*,epoch,batch_index):
        targets=[];queries=[]
        for row,(obj,view) in enumerate(zip(batch.object_ids,batch.views)):
            selection=stable_rng(self.config.patch_selection_seed,'queries',epoch,batch_index,obj,view).choice(64,self.config.patch.patches_per_cloud,replace=False)
            permutation=self.assignments[self.pair_rows[obj,view]]
            _,candidates,stats=self.cache.get('train',obj)
            local=[]
            for query in selection:
                rng=stable_rng(self.config.neighbor_sampling_seed,'neighbors',epoch,batch_index,obj,view,int(query))
                region=permutation[query]
                valid=candidates[region,:stats['candidate_counts'][region]]
                indices=rng.choice(valid,256,replace=False)
                local.append(batch.targets[row,indices])
            targets.append(local);queries.append(selection)
        return np.asarray(targets,dtype=np.float32),np.asarray(queries,dtype=np.int32)

    def iter_epoch(self,epoch,*,batch_size,start_batch=0):
        from data_processing.batching import batch_to_model_arrays
        for index,batch in enumerate(self.dataset.iter_epoch(epoch,batch_size=batch_size,start_batch=start_batch),start=start_batch):
            observations,mask,_=batch_to_model_arrays(batch,width=self.config.input_pad_width)
            targets,queries=self.sample(batch,epoch=epoch,batch_index=index)
            yield batch,(observations,mask,targets),queries
