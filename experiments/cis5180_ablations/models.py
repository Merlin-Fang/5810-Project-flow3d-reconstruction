"""PCN control: unchanged PCN layers; a deterministic 1024→64 linear adapter."""
from functools import partial
import jax
import jax.numpy as jnp
from flax import nnx
from experiments.cis5180_16k.models import PCNEncoder, PCNCVAE, MLP, counters, count
from experiments.cis5180_16k.chamfer import chamfer


class DeterministicPCN(nnx.Module):
    def __init__(self, seed=0):
        self.kind = 'det_pcn'
        # decode() calls this field latent, but here it is a deterministic feature width.
        self.latent = 64
        r = nnx.Rngs(seed)
        self.encoder = PCNEncoder(r)
        self.condition_adapter = nnx.Linear(1024, 64, rngs=r)
        self.coarse_decoder = MLP([1088, 1024, 1024, 3072], r)
        self.folding_decoder = MLP([1093, 512, 512, 3], r)
        counters(self, seed)

    def forward(self, partial, mask):
        condition = self.encoder(partial, mask)
        return PCNCVAE.decode(self, condition, self.condition_adapter(condition))

    def loss(self, partial, mask, target, key, config):
        del key  # State replay retains a training RNG, but the objective consumes no noise.
        assert target.shape[1:] == (16384, 3)
        coarse, dense = self.forward(partial, mask)
        c = chamfer(coarse, target, **config['chamfer'])
        d = chamfer(dense, target, **config['chamfer'])
        return c + d, dict(coarse_cd=c, dense_cd=d)


predict = nnx.jit(lambda model, partial, mask: model.forward(partial, mask)[1])
forward = nnx.jit(lambda model, partial, mask: model.forward(partial, mask))


def inventory(model):
    groups = {name: count(getattr(model, name)) for name in
              ['encoder', 'condition_adapter', 'coarse_decoder', 'folding_decoder']}
    return dict(groups, total_trainable=count(model), inference_active=count(model), dormant=0)


@partial(nnx.jit, static_argnames=('mode',))
def cvae_predict(model, partial, mask, key, *, mode='sample'):
    """Prior-only original decoder. Explicit epsilon is controlled by the caller's key."""
    condition = model.condition(partial, mask)
    mu, logvar = model.prior(condition)
    from experiments.cis5180_16k.models import normal
    epsilon = normal(key, mu.shape)
    z = mu if mode == 'mean' else mu + jnp.exp(.5 * logvar) * epsilon
    prediction = model.decode(condition, z)[1]
    return prediction, condition, mu, jnp.exp(.5 * logvar)
