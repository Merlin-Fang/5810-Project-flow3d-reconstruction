"""Public16K completion adapter. GT is never an inference argument.

This thin composition does not change serialized model/optimizer definitions.
Paired Stage-1 provenance comes from the trained refiner's immutable cache.
"""
from pathlib import Path
import jax
from flax import nnx
from .data import read,digest
from .engine import state_hash,source_hashes,model_factory
from .models import sample
from .rfnet import sample_rf
from .integrity import verify_sources


def load_inference_model(run,checkpoint=None):
    """Model-only restore: never opens a GT array or the generated cache array."""
    verify_sources()
    if jax.default_backend()!='gpu':raise RuntimeError('Completion inference requires GPU; no implicit CPU fallback')
    import orbax.checkpoint as ocp
    run=Path(run).resolve();config=read(run/'config.json')
    checkpoint=Path(checkpoint or read(run/'latest.json')['path']).resolve();receipt=read(checkpoint/'receipt.json')
    assert digest(run/'config.json')==receipt['config_sha256'] and source_hashes()==config['source_hashes']
    model=model_factory(config['model'],config['seed'],config);target={'model':nnx.state(model)};cp=ocp.PyTreeCheckpointer()
    try:state=cp.restore(checkpoint/'state',args=ocp.args.PyTreeRestore(item=target,partial_restore=True,restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
    finally:cp.close()
    nnx.update(model,state['model']);assert state_hash(model)==receipt['model_sha256']
    return model,config,receipt


class CompletionPredictor:
    output_points=16384
    def __init__(self,run):
        model,config,receipt=load_inference_model(run)
        self.refiner=None;self.metadata=dict(config=config,checkpoint=receipt)
        if model.kind=='cvae':self.generator=model
        elif model.kind=='rfnet':
            manifest=Path(config['coarse_cache'])/'manifest.json';meta=read(manifest)
            assert digest(manifest)==receipt['cursor']['source_cache_sha256']
            assert meta['stage1_seed']==config['seed'] and meta['sampling']=='Euler50'
            self.generator,_,source_receipt=load_inference_model(meta['stage1_run'],meta['stage1_checkpoint'])
            assert state_hash(self.generator)==meta['stage1_model_sha256']
            self.refiner=model;self.metadata.update(stage1_checkpoint=source_receipt,stage1_sampling='Euler50')
        else:raise ValueError('A complete16K FM predictor needs the trained RFNet run; bare Stage1 outputs2048')
    def sample(self,partial,mask,key):
        result=sample(self.generator,partial,mask,key)
        if self.refiner is not None:result=sample_rf(self.refiner,partial,mask,key,result)
        assert result.shape==(len(partial),16384,3)
        return result
    __call__=sample


def load_completion(run):return CompletionPredictor(run)
