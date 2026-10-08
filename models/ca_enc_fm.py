"""Conditional flow-matching model with CROSS-ATTENTION conditioning (Encoder + Decoder + ODE
sampler). Drop-in replacement for `transenc_fm`: swap the import in train/eval and nothing else
changes.

Motivation (see examples/lgcp_synthetic/debug_conditioning.py): in `transenc_fm` the encoder
mean-pools its per-point features into ONE vector c and the decoder consumes it through global
FiLM (scale, shift) -- wiring verified correct, but the pooled c is barely more separable across
instances than across context re-draws of the same instance. Here the bottleneck is removed on
both sides:
  * the encoder keeps a SET of `num_slices` conditioning tokens (a final Transolver-style
    soft-slicing pool) instead of one mean,
  * the decoder's blocks cross-attend from each point into that token set, so the conditioning
    a point receives can depend on where the point is -- exactly what a spatially varying
    intensity needs and what a single global (scale, shift) cannot express.

API contract, kept identical to transenc_fm so downstream files transfer directly:
    build_model(config)                       -> FM     (same config fields; decoder.num_heads
                                                         is optional and defaults to 4)
    model(clouds, targets)                    -> scalar flow-matching loss (the training pass)
    model.encoder(clouds [B, N, in_dim])      -> conditioning "c" for each cloud; here c is
                                                 [B, num_slices, embedding_dim] instead of
                                                 [B, embedding_dim] -- per-instance indexing
                                                 c[i] works exactly as before
    sample(model, config, c_i, key, n_sample) -> [n_sample, in_dim], where c_i = encoder(...)[i]
"""
import jax
import jax.numpy as jnp
from jax import random
from flax import nnx

from .transenc_fm import TimeEmbedding, TransolverBlock
from .coupling import pair


def body_penetration(x1_hat, body, eps=1e-4):
    """One-sided penetration depth of `x1_hat` [B, P, 2] into each instance's airfoil body.

    `body` = (xg, yu, yl, A, c) from AirfRANSMeshDataset.body_batch: per-instance chordwise
    stations and exact upper/lower surface tables (built from the airfoil's ORDERED surface
    polygon), plus the affine that maps the model's INTERNAL frame into that airfoil's
    chord-aligned frame.

    signed_dist = min(y - y_lower(x), y_upper(x) - y), POSITIVE INSIDE the body (agreed
    convention). Outside the chord range jnp.interp clamps to the endpoint values, where the two
    surfaces meet, so signed_dist <= 0 there and the chord-range gate needs no branch.

    Returned as a ONE-SIDED HINGE, relu(signed_dist - eps): exactly zero value AND zero gradient
    for any point outside the body, so points already outside are never pushed further away.
    `eps` (in chord units) exists because ~0.57% of real mesh nodes lie exactly ON the surface
    (their cached sdf is exactly 0) and float round-trip through the frame maps them to at most
    6.6e-6 chord inside; 1e-4 sits above that noise floor and far below both the ~1e-3 chord
    surface-node spacing and the ~0.09 chord depths actually being penalised. Measured over all
    800,000 cached mesh nodes, this makes the hinge exactly 0 on every genuinely exterior point.

    Differentiable end to end: an affine map, jnp.interp, and relu."""
    xg, yu, yl, A, c = body
    q = jnp.einsum("bpi,bij->bpj", x1_hat, A) + c[:, None, :]
    qx, qy = q[..., 0], q[..., 1]
    interp = jax.vmap(jnp.interp)                       # per-instance tables
    d = jnp.minimum(qy - interp(qx, xg, yl), interp(qx, xg, yu) - qy)
    return jax.nn.relu(d - eps)


class CrossAttnResBlock(nnx.Module):
    """Residual block over per-point features: each point is a single attention query into the
    instance's conditioning tokens, followed by a per-point MLP. Replaces FiLMResBlock -- instead
    of one global (scale, shift) shared by every point, each point pulls location-relevant
    conditioning from the token set."""
    def __init__(self, dim, cond_dim, num_heads, rngs, film_dim=0, film_hidden=64):
        assert dim % num_heads == 0
        self.dim = dim
        # FiLM on the FFN's hidden activation (examples/AirfRANS_mesh's AoA-conditioning test).
        # film_dim=0 -> no modules created, no behaviour change whatsoever.
        self.film_dim = film_dim
        if film_dim:
            self.film1 = nnx.Linear(film_dim, film_hidden, rngs=rngs)
            # ZERO-INIT the output layer so gamma = 1 + 0 and beta = 0 at step 0: the block starts
            # functionally IDENTICAL to the unconditioned one, and any divergence during training is
            # attributable to the conditioning rather than to a different initialization.
            self.film2 = nnx.Linear(film_hidden, 2 * dim, rngs=rngs,
                                    kernel_init=jax.nn.initializers.zeros,
                                    bias_init=jax.nn.initializers.zeros)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nnx.LayerNorm(dim, rngs=rngs)
        self.q = nnx.Linear(dim, dim, rngs=rngs)
        self.kv = nnx.Linear(cond_dim, dim * 2, rngs=rngs)
        self.proj = nnx.Linear(dim, dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(dim, rngs=rngs)
        self.lin1 = nnx.Linear(dim, dim, rngs=rngs)
        self.lin2 = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, h, tokens, film=None):
        B, P, D = h.shape
        T = tokens.shape[1]
        q = self.q(self.norm1(h)).reshape(B, P, self.num_heads, self.head_dim)
        kv = self.kv(tokens).reshape(B, T, 2, self.num_heads, self.head_dim)
        k, v = kv[:, :, 0], kv[:, :, 1]
        attn = jax.nn.softmax(jnp.einsum("bphd,bthd->bhpt", q, k) * self.scale, axis=-1)
        out = jnp.einsum("bhpt,bthd->bphd", attn, v).reshape(B, P, D)
        h = h + self.proj(out)
        a = nnx.silu(self.lin1(self.norm2(h)))                         # [B, P, dim]
        if self.film_dim:
            # Standard FiLM: h' = gamma * activation(W1 h + b1) + beta, then W2 h' + b2.
            # gamma/beta are per-INSTANCE (one AoA per simulation), broadcast over the point axis.
            gb = self.film2(nnx.silu(self.film1(film)))                # [B, 2 * dim]
            gamma, beta = gb[:, : self.dim], gb[:, self.dim:]
            a = (1.0 + gamma)[:, None, :] * a + beta[:, None, :]
        h = h + self.lin2(a)
        return h


class Decoder(nnx.Module):
    """Flow-matching velocity field v(x_t, t, tokens) over batched point sets [B, P, in_dim].
    Time enters additively on the point (query) side -- t is per-point, the tokens are per-
    instance -- and conditioning enters through cross-attention in every block."""
    def __init__(self, in_dim, embedding_dim, config, rngs, film_dim=0, film_hidden=64):
        dim = config.hidden_dim
        num_heads = config.get("num_heads", 4)
        self.time_embedding = TimeEmbedding(embedding_dim, dim, rngs=rngs)
        self.input_proj = nnx.Linear(in_dim, dim, rngs=rngs)
        # Each block gets its OWN FiLM MLP -- this codebase does not share parameters across
        # modules, and each depth may want a different modulation.
        self.blocks = nnx.List([
            CrossAttnResBlock(dim, embedding_dim, num_heads, rngs=rngs,
                              film_dim=film_dim, film_hidden=film_hidden)
            for _ in range(config.num_layers)
        ])
        self.out_norm = nnx.LayerNorm(dim, rngs=rngs)
        self.out = nnx.Linear(dim, in_dim, rngs=rngs)

    def __call__(self, x, t, tokens, film=None):
        B, P, _ = x.shape
        h = self.input_proj(x) + self.time_embedding(t.reshape(-1)).reshape(B, P, -1)
        for block in self.blocks:
            h = block(h, tokens, film=film)
        return self.out(self.out_norm(h))


class Encoder(nnx.Module):
    """Transolver slicing encoder: point cloud [B, N, in_dim] -> conditioning tokens
    [B, num_slices, embedding_dim]. Identical trunk to transenc_fm's Encoder; only the head
    differs -- a final soft-slicing pool into `num_slices` tokens (the same slice/weighted-mean
    operation the TransolverBlocks use internally) instead of `mean(h, axis=1)`, so per-region
    information survives pooling instead of being averaged into one vector.

    `mask` (optional [B, N] bool, True at real points / False at padding -- for
    examples/earthquake_fault_windows' ragged instances) is threaded through every TransolverBlock
    and the final soft-slicing pool below (both aggregate over the point axis N), so a real point's
    conditioning tokens are invariant to how much padding shares its batch. Default None reproduces
    the original unmasked forward byte-for-byte (sakura/lgcp never pad)."""
    def __init__(self, in_dim, embedding_dim, config, rngs):
        dim = config.hidden_dim
        self.input_proj = nnx.Linear(in_dim, dim, rngs=rngs)
        self.blocks = nnx.List([
            TransolverBlock(dim, config.num_slices, config.num_heads, rngs=rngs)
            for _ in range(config.num_layers)
        ])
        self.norm = nnx.LayerNorm(dim, rngs=rngs)
        self.token_proj = nnx.Linear(dim, config.num_slices, rngs=rngs)
        self.out1 = nnx.Linear(dim, embedding_dim, rngs=rngs)
        self.out2 = nnx.Linear(embedding_dim, embedding_dim, rngs=rngs)

    def __call__(self, points, mask=None):
        h = self.input_proj(points)
        for block in self.blocks:
            h = block(h, mask=mask)
        h = self.norm(h)
        w = nnx.softmax(self.token_proj(h), axis=-1)                       # [B, N, T]
        if mask is not None:
            w = w * mask[..., None].astype(w.dtype)                        # drop padded points
        tokens = jnp.einsum("bnt,bnd->btd", w, h) / (jnp.sum(w, axis=1)[:, :, None] + 1e-6)
        return self.out2(nnx.silu(self.out1(tokens)))                      # [B, T, emb]


class FM(nnx.Module):
    """Encoder + cross-attention conditional flow-matching decoder. __call__ IS the training
    forward pass and returns the loss directly (same contract as transenc_fm.FM; points stay
    [B, P, D] instead of being flattened, since attention needs the instance axis)."""
    def __init__(self, config, rngs):
        # FiLM AoA conditioning (examples/AirfRANS_mesh/configs/cross_attn_film_aoa.py). Absent or
        # False -> film_dim 0, no FiLM modules, and every existing config is byte-identical.
        self.film_dim = 2 if bool(config.get("film_aoa", False)) else 0
        self.encoder = Encoder(config.in_dim, config.embedding_dim, config.encoder, rngs=rngs)
        self.decoder = Decoder(config.in_dim, config.embedding_dim, config.decoder, rngs=rngs,
                               film_dim=self.film_dim,
                               film_hidden=int(config.get("film_hidden", 64)))
        self.rngs = rngs
        # noise->target coupling (src/models/coupling.py); default independent = unchanged behavior.
        self.coupling = config.get("coupling", "independent")
        self.ot_epsilon = config.get("ot_epsilon", 0.1)
        self.ot_iters = config.get("ot_iters", 100)
        # Body-penetration penalty (examples/AirfRANS_mesh). 0.0 -> the loss below is byte-identical
        # to before and `body` is never touched, so every existing config is unaffected.
        self.body_penalty_coeff = float(config.get("body_penalty_coeff", 0.0))
        self.body_penalty_t_power = float(config.get("body_penalty_t_power", 1.0))
        self.body_penalty_eps = float(config.get("body_penalty_eps", 1e-4))

    def _body_term(self, x_t, t, pred, body):
        """Body-penetration penalty, 0.0 (and no computation) unless enabled.

        The final point is estimated by a ONE-STEP JUMP from the current state,
        x1_hat = x_t + (1 - t) * v_theta(x_t, t), using `pred` -- the velocity already computed for
        the flow-matching term -- so this costs no extra forward pass.

        The hinge is weighted by t ** body_penalty_t_power: early in the trajectory (t -> 0) the
        state is still mostly noise and the jump estimate says little, so the penalty is discounted
        there and concentrated where x1_hat is actually informative. Reduction is a plain mean over
        (batch, point), matching the unmasked target reduction this experiment uses."""
        if self.body_penalty_coeff == 0.0 or body is None:
            return 0.0
        x1_hat = x_t + (1.0 - t)[..., None] * pred
        pen = body_penetration(x1_hat, body, self.body_penalty_eps)
        w = t ** self.body_penalty_t_power
        return self.body_penalty_coeff * jnp.mean(w * pen)

    def _check_film(self, film):
        """A model built with FiLM must never silently run without its conditioning -- that would
        look like a valid run and quietly answer the wrong question. Delegates to the module-level
        `require_film` so the loss path and the sampler share one implementation."""
        require_film(self, film)
        return film

    def __call__(self, clouds, target_points, context_mask=None, target_mask=None, body=None,
                 film=None):
        """`context_mask` [B, N] excludes padded CONTEXT points from the encoder's slice pools.
        `target_mask` [B, P] excludes padded TARGET points from the loss -- needed by
        examples/GBIF_desert's ragged per-instance sampling, where the target count varies per
        instance (156..510) and so must be padded too. earthquake_fault_windows never needed this
        (its n_target is a fixed 8, so targets are never padded), hence there was no prior
        implementation to reuse.

        Reduction with a target_mask is PER-INSTANCE-then-batch: each instance's masked mean is
        computed first, then averaged over the batch, so every instance contributes 1/B of the
        gradient regardless of how many real target points it has. The alternative (one global
        masked mean) would weight a 5099-point species ~3.3x a 1559-point one, which is wrong when
        the objective is per-instance reconstruction. Default None reproduces the original
        unmasked `jnp.mean` byte-for-byte, so every existing caller is unaffected.

        `body`, when the body-penetration penalty is enabled, is the tuple from
        AirfRANSMeshDataset.body_batch; see _body_term.

        NOTE: with coupling="ot" the padded rows would also enter the Sinkhorn cost. That is not a
        problem for any current config (all use the default independent coupling, where `pair` is
        the identity), but an OT + ragged-target combination would need the mask threaded into
        `pair` as well."""
        B, P, D = target_points.shape
        self._check_film(film)
        tokens = self.encoder(clouds, mask=context_mask)
        x1 = target_points
        t = random.uniform(self.rngs.noise(), (B, P))
        noise = random.normal(self.rngs.noise(), x1.shape)
        # noise->target pairing per instance (batch row = instance); identity for independent.
        x0, x1 = pair(self.coupling, noise, x1, jnp.arange(B), self.ot_epsilon, self.ot_iters)
        x_t = (1 - t)[..., None] * x0 + t[..., None] * x1
        target_v = x1 - x0
        pred = self.decoder(x_t, t, tokens, film=film)
        err = (target_v - pred) ** 2                                   # [B, P, D]
        if target_mask is None:
            return jnp.mean(err) + self._body_term(x_t, t, pred, body)
        m = target_mask[..., None].astype(err.dtype)                   # [B, P, 1]
        # sum(m, (1,2)) counts this instance's REAL target points (last axis is size 1); scaling by
        # D makes the per-instance value a mean over (point, dim), identical to jnp.mean(err) when
        # every point is real.
        per_instance = jnp.sum(err * m, axis=(1, 2)) / (jnp.sum(m, axis=(1, 2)) * D + 1e-6)
        return jnp.mean(per_instance) + self._body_term(x_t, t, pred, body)


def require_film(model, film):
    """Validate FiLM conditioning against `model`, whatever FM class it is.

    Module-level rather than a method because `rff_ca.sample` and `leveled_rff.sample` are ALIASES
    of the sampler below (`sample = ca_enc_fm.sample`), so it is routinely handed an FM instance
    from another module that has no FiLM attributes at all. `getattr(..., 0)` makes those a clean
    no-op while still catching both real mistakes: a FiLM model asked to generate without its
    conditioning, and conditioning handed to a model that cannot use it."""
    has_film = int(getattr(model, "film_dim", 0))
    if has_film and film is None:
        raise ValueError(
            "this model was built with film_aoa=True but no `film` conditioning was passed; "
            "pass the [B, film_dim] vector from AirfRANSMeshDataset.film_batch()")
    if film is not None and not has_film:
        raise ValueError(f"{type(model).__name__} has no FiLM path, but `film` was passed")


def sample(model, config, c, rng_key, n_sample, film=None):
    """Generate n_sample points from the distribution encoded by c, by integrating the ODE
    dx/dt = v(x, t, c) from noise (t=0) to data (t=1) with Euler steps via lax.scan.
    `c` is one instance's conditioning tokens, i.e. model.encoder(clouds)[i] -- shape
    [num_slices, embedding_dim]. Same signature and return shape as transenc_fm.sample."""
    require_film(model, film)
    return _sample(model, c, rng_key, n_sample, config.in_dim, config.num_integration_steps, film)


@nnx.jit(static_argnames=('n_sample', 'in_dim', 'num_integration_steps'))
def _sample(model, c, rng_key, n_sample, in_dim, num_integration_steps, film=None):
    x = random.normal(rng_key, (1, n_sample, in_dim))
    tokens = c[None]                                   # one instance -> batch of 1
    dt = 1.0 / num_integration_steps

    def scan_body(x, i):
        t = jnp.full((1, n_sample), i * dt)
        # `film` is a Python-level value at trace time, so this branch is static. It must be a
        # branch rather than always passing film=None: rff_ca and leveled_rff alias this sampler
        # (sample = ca_enc_fm.sample) but their Decoders take no `film` argument at all, so passing
        # the keyword unconditionally is a TypeError for every RFF model.
        v = model.decoder(x, t, tokens) if film is None else model.decoder(x, t, tokens, film=film)
        return x + dt * v, None

    x, _ = jax.lax.scan(scan_body, x, jnp.arange(num_integration_steps))
    return x[0]


def build_model(config):
    """One canonical model, parameterized entirely by `config` (no dataset-specific wiring)."""
    return FM(config, rngs=nnx.Rngs(config.seed))
