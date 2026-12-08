"""Only released data; no historical feature caches or weights are required."""
from pathlib import Path
import hashlib,json
import numpy as np
from data_processing.dataset import PointCloudDataset,protect_official_test_split
from data_processing.splits import stable_rng
from models.utils import pad_ragged

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write(path,value):
    path=Path(path)
    def convert(x):
        if isinstance(x,Path):return str(x)
        if hasattr(x,'tolist'):return x.tolist()
        raise TypeError(type(x))
    with path.open('x') as f:json.dump(value,f,indent=2,default=convert,allow_nan=False);f.write('\n')


def read(path):return json.loads(Path(path).read_text())


class Data:
    def __init__(self,config,verify=False):
        protect_official_test_split(ROOT/'data');self.config=config;self.seed=config.get('seed',0)
        self.dataset=PointCloudDataset(ROOT/config['dataset_path'],train_seed=self.seed,verify=verify,splits=('train','val'))
        self.pairs=[(x['object_id'],int(x['view'])) for x in self.dataset.pairs['train']]
        self.rows={obj:i for i,obj in enumerate(self.dataset.train_ids)};self.orders={}
        self.fingerprint=self.dataset.manifest['fingerprint'];self.targets=None;self.cache=None
        assert not(set(self.dataset.train_ids)&set(self.dataset.val_ids))
    def attach_targets(self):
        path=ROOT/self.config['target_cache'];metadata=read(path/'manifest.json')
        assert metadata['data_fingerprint']==self.fingerprint
        assert metadata['train_ids']==list(self.dataset.train_ids) and metadata['val_ids']==list(self.dataset.val_ids)
        self.targets={s:np.load(path/f'{s}_points.npy',mmap_mode='r') for s in ['train','val']}
        for s in self.targets:
            assert self.targets[s].shape==(len(self.dataset.ids[s]),2048,3)
            assert digest(path/f'{s}_points.npy')==metadata['hashes'][s]['points']
        return metadata
    def attach_cache(self,path,purpose):
        path=Path(path).resolve();meta=read(path/'manifest.json')
        assert meta['split']=='train' and meta['data_fingerprint']==self.fingerprint and meta['coarse_points']==2048
        assert meta['sampling']=='Euler50' and meta['source_model']=='fm'
        assert meta['stage1_seed']==self.seed,'Each RFNet seed requires its own independently trained FM seed'
        if purpose=='full':
            assert meta['purpose']=='full' and meta['stage1_updates']>=self.config['minimum_full_stage1_updates']
            assert meta['distinct_pairs']==len(self.pairs),'Full RFNet requires its own complete training-pair cache'
        cp=Path(meta['stage1_checkpoint']);assert digest(cp/'receipt.json')==meta['stage1_receipt_sha256']
        coarse=np.load(path/'coarse.npy',mmap_mode='r');assert coarse.shape==(len(meta['pairs']),2048,3)
        assert digest(path/'coarse.npy')==meta['coarse_sha256']
        for obj,view in meta['pairs']:assert (obj,view) in self.dataset._pair_rows['train']
        self.cache=(meta,coarse,path)
        return meta
    def order(self,start,count):
        n=len(self.cache[0]['pairs']) if self.cache else len(self.pairs)
        positions=np.arange(start,start+count);answer=np.empty(count,np.int32)
        for epoch in np.unique(positions//n):
            token=(int(epoch),n)
            if token not in self.orders:self.orders[token]=stable_rng(self.seed,'rf_cache_order' if self.cache else 'epoch_order',int(epoch)).permutation(n)
            take=positions//n==epoch;answer[take]=self.orders[token][positions[take]%n]
        return answer
    def batch(self,start,count,kind):
        ix=self.order(start,count);pairs=[tuple(self.cache[0]['pairs'][i]) if self.cache else self.pairs[i] for i in ix]
        examples=[self.dataset.example('train',obj,view=int(view)) for obj,view in pairs]
        p,mask=pad_ragged([e.observation for e in examples],width=2048,dim=3)
        if kind=='fm':target=np.array([self.targets['train'][self.rows[obj]] for obj,_ in pairs])
        else:target=np.array([e.target for e in examples])
        coarse=np.asarray(self.cache[1][ix]) if self.cache else None
        assert p.shape==(count,2048,3) and target.shape==(count,2048 if kind=='fm' else 16384,3)
        return p,mask,target,coarse
    def validation(self,index):
        obj=self.dataset.val_ids[index];ex=self.dataset.example('val',obj,view=0)
        p,mask=pad_ragged([ex.observation],width=2048,dim=3)
        return p,mask,np.asarray(ex.target)[None],obj
    def cursor(self,presentations,batch):
        n=len(self.cache[0]['pairs']) if self.cache else len(self.pairs)
        return dict(pair_presentations=presentations,epoch=presentations//n,within_epoch_offset=presentations%n,pair_count=n,
            next_source_rows=self.order(presentations,batch).tolist(),seed=self.seed,data_fingerprint=self.fingerprint,
            source_cache_sha256=digest(self.cache[2]/'manifest.json') if self.cache else None)


def prepare_targets(config,out,batch=16):
    """Rebuild canonical FPS2048 directly from released GT16K, on GPU."""
    import jax,jax.numpy as jnp,time
    from .geometry import fps,gather
    out=Path(out);out.mkdir(parents=True,exist_ok=False);data=Data(config,verify=True)
    @jax.jit
    def generate(x):
        index,_=fps(x,jnp.ones(x.shape[:2],bool),2048)
        return gather(x,index),index
    timing={};hashes={}
    for split in ['train','val']:
        n=len(data.dataset.ids[split]);points=np.lib.format.open_memmap(out/f'{split}_points.npy',mode='w+',dtype='f',shape=(n,2048,3))
        indices=np.lib.format.open_memmap(out/f'{split}_indices.npy',mode='w+',dtype='i',shape=(n,2048));st=time.perf_counter()
        for start in range(0,n,batch):
            raw=np.asarray(data.dataset.points[split][start:min(start+batch,n)]);k=len(raw)
            if k<batch:raw=np.concatenate((raw,np.repeat(raw[-1:],batch-k,axis=0)))
            p,ix=generate(jax.device_put(raw));points[start:start+k]=np.asarray(p)[:k];indices[start:start+k]=np.asarray(ix)[:k]
            if start%(batch*20)==0:print('FPS2048',split,start,n,flush=True)
        points.flush();indices.flush();timing[split]=time.perf_counter()-st
        hashes[split]=dict(points=digest(out/f'{split}_points.npy'),indices=digest(out/f'{split}_indices.npy'))
    write(out/'manifest.json',dict(data_fingerprint=data.fingerprint,train_ids=list(data.dataset.train_ids),val_ids=list(data.dataset.val_ids),
        algorithm='GPU exact farthest point sampling, initial first released point; 2048 points selected directly from GT16384',
        points=2048,hashes=hashes,seconds=timing,no_historical_cache_dependency=True))
