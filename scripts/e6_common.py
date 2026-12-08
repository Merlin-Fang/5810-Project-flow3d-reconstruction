"""E6 production optimizer, exact state I/O, and released-observation loader."""
from pathlib import Path
import sys,os,time,json
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.overnight_core import write,read,utc,file_hash,install_data_allowlist,hash_module,optimizer_counts


def active(path,kind):
    # C0 instantiates historical spatial arrays but never uses them.
    return kind=='DET' or not ('spatial' in path or path.startswith('decoder/memory/'))


def leaves(state):
    import jax
    return [('/'.join(str(getattr(k,'key',getattr(k,'idx',k))) for k in path),jax.random.key_data(v) if jax.dtypes.issubdtype(v.dtype,jax.dtypes.prng_key) else v)
            for path,v in jax.tree_util.tree_flatten_with_path(state)[0]]


def optimizer(m,batch=16):
    import jax,optax
    from flax import nnx
    horizon=960000//batch
    schedule=optax.warmup_cosine_decay_schedule(init_value=0.,peak_value=1e-4,warmup_steps=500,
                                               decay_steps=horizon,end_value=1e-5)
    state=nnx.state(m,nnx.Param)
    def labels(params):return jax.tree_util.tree_map_with_path(lambda path,x:('encoder' if str(getattr(path[0],'key',''))=='encoder' else 'decoder')
         if active('/'.join(str(getattr(k,'key',getattr(k,'idx',k))) for k in path),m.kind) else 'inactive',params)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.multi_transform({
        'encoder':optax.adam(lambda n:.1*schedule(n)), 'decoder':optax.adam(schedule), 'inactive':optax.set_to_zero()},labels))
    return nnx.Optimizer(m,tx,wrt=nnx.Param),schedule


def production_step(m,opt,p,mask,y,*,poison=False):
    import jax,jax.numpy as jnp,optax
    from flax import nnx
    value,grad=nnx.value_and_grad(lambda model:model.loss(p,mask,y,model.key[...]))(m)
    if poison:grad=jax.tree.map(lambda x:x*jnp.nan,grad)
    norm=optax.tree.norm(grad);finite=jnp.isfinite(value)&jnp.isfinite(norm)
    def update(model,optim,gradient):
        optim.update(model,gradient)
        model.key[...]=jax.random.split(model.key[...])[1]
        model.updates[...]+=1;model.presentations[...]+=len(p)
    def skip(model,optim,gradient):pass
    nnx.cond(finite,update,skip,m,opt,grad)
    return value,norm,finite,grad


def train_functions():
    from flax import nnx
    return nnx.jit(production_step,static_argnames=('poison',))


def synchronize(m,opt,result):
    import jax
    from flax import nnx
    jax.block_until_ready((nnx.state(m),nnx.state(opt),result))


class LiveData:
    def __init__(self):
        import numpy as np
        from scripts.overnight_core import PairCache
        self.cache=PairCache();self.data=self.cache.dataset(train=True);self.np=np
        assert not(set(self.cache.train_ids)&set(self.cache.val_ids))
    def batch(self,start,count,rows=None):
        from models.utils import pad_ragged
        np=self.np
        rows=self.cache.source_rows(start,count) if rows is None else np.asarray(rows)
        pairs=[self.cache.pairs[int(i)] for i in rows]
        partials=[self.data.example('train',obj,view=int(v)).observation for obj,v in pairs]
        p,mask=pad_ragged(partials,width=2048,dim=3)
        targets=np.asarray(self.cache.targets['train'][[self.cache.train_ids.index(obj) for obj,v in pairs]])
        return p,mask,targets
    def validation(self,i):
        from models.utils import pad_ragged
        ex=self.data.example('val',self.cache.val_ids[i],view=0)
        return pad_ragged([ex.observation],width=2048,dim=3)


def save(m,opt,run,tag=None):
    import orbax.checkpoint as ocp
    from flax import nnx
    import jax,numpy as np
    count=int(m.updates[...]);assert count==int(opt.step[...])
    dest=Path(run)/'checkpoints'/(tag or f'update_{count:08d}');dest.mkdir(parents=True,exist_ok=False)
    assert str(dest.resolve()).startswith(str(ROOT/'runs/E6_'))
    for _,v in leaves(nnx.state(m)) + leaves(nnx.state(opt)):
        if not jax.dtypes.issubdtype(v.dtype,jax.dtypes.prng_key):assert np.isfinite(np.asarray(v)).all()
    cp=ocp.PyTreeCheckpointer()
    try:cp.save((dest/'default').resolve(),{'model':nnx.state(m),'optimizer':nnx.state(opt)})
    finally:cp.close()
    receipt=dict(checkpoint=str(dest),updates=count,pairs=int(m.presentations[...]),model_sha256=hash_module(m),
         optimizer_sha256=hash_module(opt),encoder_sha256=hash_module(m.encoder) if hasattr(m,"encoder") else None,optimizer_counts=optimizer_counts(opt),saved_utc=utc())
    write(dest/'receipt.json',receipt);write(Path(run)/'latest_checkpoint.json',receipt)
    return receipt


def restore(m,opt,dest):
    from scripts.overnight_core import restore_full
    restore_full(m,opt,dest)
    receipt=read(Path(dest)/'receipt.json')
    assert hash_module(m)==receipt['model_sha256'] and hash_module(opt)==receipt['optimizer_sha256']
    assert int(m.updates[...])==int(opt.step[...])==receipt['updates']
    return receipt
