"""Secondary RFNet ablation: local coarse-only refinement, no partial branch."""
import jax.numpy as jnp
from flax import nnx
from models.e6_rfnet import RFNet


class CoarseOnly(RFNet):
    def __init__(self,scale=.05,seed=66077):
        super().__init__(factor=4,scale=scale,seed=seed)
        for name in ['partial_features','transfer1','transfer2','transfer_weight']:delattr(self,name)
    def features(self,coarse,unused_partial,unused_mask,detach_partial=False):
        origin=coarse.mean(1,keepdims=True)
        feature=self.coarse_features(coarse,jnp.ones(coarse.shape[:2],bool),origin)
        return self.fusion_norm(self.fusion2(nnx.silu(self.fusion1(jnp.concatenate((feature,jnp.zeros_like(feature)),-1)))))


coarse_predict=nnx.jit(lambda model,coarse:model(coarse,None,None)[1])
