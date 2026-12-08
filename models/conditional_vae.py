"""Conditional point-set VAE in the project's existing Flax NNX framework.

The partial encoder is exactly the selected Vanilla FM's trainable encoder,
initialized from scratch. Complete geometry enters only loss/posterior, never
sample. Reconstruction is exact half-symmetric squared Chamfer; reporting uses
the unchanged canonical Euclidean Chamfer in flow3d.evaluation.metrics.
"""
from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx

from models.ca_enc_fm import Encoder
from models.overnight_diagnostics import exact_squared_chamfer


def diagonal_kl(q_mean, q_logvar, p_mean, p_logvar):
    """KL(q||p), per cloud and dimension (nats)."""
    return .5 * (p_logvar - q_logvar +
                 (jnp.exp(q_logvar) + jnp.square(q_mean - p_mean)) *
                 jnp.exp(-p_logvar) - 1.)


def reparameterize(mean, logvar, key):
    return mean + jnp.exp(.5 * logvar) * jax.random.normal(key, mean.shape)


def folding_grid(n_points):
    """Fixed rectangular grid; production 16,384 = 128 x 128, no GT geometry."""
    if n_points < 4:
        raise ValueError("folding grid needs at least four points")
    rows = int(n_points ** .5)
    columns = (n_points + rows - 1) // rows
    a, b = jnp.meshgrid(jnp.linspace(-1., 1., rows),
                        jnp.linspace(-1., 1., columns), indexing="ij")
    return jnp.stack((a.ravel(), b.ravel()), -1)[:n_points]


class GaussianHead(nnx.Module):
    def __init__(self, in_dim, width, latent_dim, rngs):
        self.hidden = nnx.Linear(in_dim, width, rngs=rngs)
        self.out = nnx.Linear(width, 2 * latent_dim, rngs=rngs)

    def __call__(self, x):
        mean, logvar = jnp.split(self.out(nnx.silu(self.hidden(x))), 2, -1)
        return mean, jnp.clip(logvar, -8., 6.)


class CompleteEncoder(nnx.Module):
    """Small, permutation-invariant PointNet used only by q(z|partial,complete)."""
    def __init__(self, width, rngs):
        self.first = nnx.Linear(3, width // 2, rngs=rngs)
        self.second = nnx.Linear(width // 2, width, rngs=rngs)

    def __call__(self, complete):
        return nnx.silu(self.second(nnx.silu(self.first(complete)))).max(axis=1)


class FoldingMLP(nnx.Module):
    def __init__(self, in_dim, width, rngs):
        self.first = nnx.Linear(in_dim, width, rngs=rngs)
        self.second = nnx.Linear(width, width, rngs=rngs)
        self.out = nnx.Linear(width, 3, rngs=rngs)

    def __call__(self, x):
        return self.out(nnx.silu(self.second(nnx.silu(self.first(x)))))


class ConditionalVAE(nnx.Module):
    def __init__(self, config):
        r = nnx.Rngs(config.seed)
        self.encoder = Encoder(3, config.embedding_dim, config.encoder, r)
        self.prior = GaussianHead(config.embedding_dim, config.posterior_width,
                                  config.latent_dim, r)
        self.complete_encoder = CompleteEncoder(config.posterior_width, r)
        self.posterior = GaussianHead(config.embedding_dim + config.posterior_width,
                                      config.posterior_width, config.latent_dim, r)
        condition_dim = config.embedding_dim + config.latent_dim
        self.fold1 = FoldingMLP(condition_dim + 2, config.folding_width, r)
        self.fold2 = FoldingMLP(condition_dim + 3, config.folding_width, r)
        self.key = nnx.Variable(jax.random.PRNGKey(config.seed + 5180))
        self.updates = nnx.Variable(jnp.asarray(0, jnp.int32))
        self.presentations = nnx.Variable(jnp.asarray(0, jnp.int32))

    def condition(self, observations, mask):
        safe = jnp.where(mask[..., None], observations, 0.)
        return self.encoder(safe, mask=mask).mean(axis=1)

    def decode(self, condition, z, n_points):
        context = jnp.concatenate((condition, z), -1)
        context = jnp.broadcast_to(context[:, None],
                                   (len(context), n_points, context.shape[-1]))
        grid = jnp.broadcast_to(folding_grid(n_points), (len(context), n_points, 2))
        coarse = self.fold1(jnp.concatenate((grid, context), -1))
        return coarse + self.fold2(jnp.concatenate((coarse, context), -1))

    def sample(self, observations, mask, key, *, n_points=16384):
        """Prior-only inference: no complete-cloud argument or posterior access."""
        condition = self.condition(observations, mask)
        return self.sample_conditioned(condition, key, n_points=n_points)

    def sample_conditioned(self, condition, key, *, n_points=16384):
        """Batched prior sampling from partial-only global encoder codes."""
        mean, logvar = self.prior(condition)
        return self.decode(condition, reparameterize(mean, logvar, key), n_points)

    def loss(self, observations, mask, complete, key, *, n_points, beta):
        condition = self.condition(observations, mask)
        p_mean, p_logvar = self.prior(condition)
        q_mean, q_logvar = self.posterior(jnp.concatenate(
            (condition, self.complete_encoder(complete)), -1))
        reconstruction = self.decode(condition, reparameterize(q_mean, q_logvar, key), n_points)
        cd = exact_squared_chamfer(reconstruction, complete)
        per_dim = diagonal_kl(q_mean, q_logvar, p_mean, p_logvar)
        kl = per_dim.sum(-1).mean()
        return cd + beta * kl, dict(reconstruction_cd_l2=cd, kl_nats=kl, beta=beta,
            latent_dims_kl_gt_001=(per_dim.mean(0) > .01).sum(),
            prior_std=jnp.exp(.5 * p_logvar).mean(),
            posterior_std=jnp.exp(.5 * q_logvar).mean())


predict = nnx.jit(ConditionalVAE.sample, static_argnames=("n_points",))


def build_model(config):
    """Same module-level factory signature as the FM models."""
    return ConditionalVAE(config)


@partial(nnx.jit, static_argnames=("n_sample",))
def _sample_tokens(model, conditioning, key, *, n_sample):
    # The shared encoder returns [tokens, embedding] for one observation.
    condition = conditioning.mean(axis=0, keepdims=True)
    return model.sample_conditioned(condition, key, n_points=n_sample)[0]


def sample(model, config, conditioning, key, n_sample):
    """FM-compatible sample(model, config, encoder_tokens, key, n_sample).

    Use the unchanged flow3d.evaluation.evaluate.encode helper to obtain tokens.
    Training continues through train_step, which owns KL warmup and RNG/counters.
    The raw partial/mask predict API remains available for batched inference.
    """
    if conditioning.ndim != 2 or conditioning.shape[-1] != config.embedding_dim:
        raise ValueError("expected one observation's [tokens, embedding] encoder output")
    return _sample_tokens(model, conditioning, key, n_sample=n_sample)


def parameter_counts(model):
    count = lambda module: sum(x.size for x in jax.tree.leaves(nnx.state(module, nnx.Param)))
    total = count(model)
    posterior = count(model.complete_encoder) + count(model.posterior)
    return dict(total_trainable=total, inference_active=total - posterior,
                training_only_posterior=posterior, partial_encoder=count(model.encoder))


@partial(nnx.jit, static_argnames=("n_points", "kl_warmup_steps"))
def train_step(model, optimizer, observations, mask, complete, *, n_points,
               kl_weight, kl_warmup_steps):
    import optax
    beta = kl_weight * jnp.minimum(1., (model.updates[...] + 1) / max(1, kl_warmup_steps))
    def objective(m):
        return m.loss(observations, mask, complete, m.key[...], n_points=n_points, beta=beta)
    (loss, metrics), gradients = nnx.value_and_grad(objective, has_aux=True)(model)
    norm = optax.tree.norm(gradients)
    finite = jnp.isfinite(loss) & jnp.isfinite(norm)
    def update(m, opt, grads):
        opt.update(m, grads)
        m.key[...] = jax.random.split(m.key[...])[1]
        m.updates[...] += 1
        m.presentations[...] += len(observations)
    nnx.cond(finite, update, lambda m, opt, grads: None, model, optimizer, gradients)
    return dict(metrics, loss=loss, gradient_norm=norm, finite=finite)
