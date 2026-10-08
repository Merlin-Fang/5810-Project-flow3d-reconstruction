"""Noise -> target coupling for the flow-matching training objective.

The training loss pairs each noise sample ``x0`` with a target point ``x1``, then supervises the
velocity along the straight path between them. This module isolates that PAIRING as a single
swappable step, so the coupling can be changed without touching interpolation, the encoder/decoder,
the loss, eval, or logging. Every implementation shares one interface::

    pair_*(x0, x1, instance_ids) -> (x0_paired, x1_paired)

with ``x0``, ``x1`` of shape ``[B, P, in_dim]`` -- one INSTANCE per row along axis 0 (each of a
batch row's P target points belongs to the same icon+pose). Pairing is only ever *within* a row;
nothing is matched across instances. ``instance_ids`` (``[B]``) is kept for interface generality
(the current callers pass ``jnp.arange(B)``, one instance per row) and is unused while every row is
its own instance. Whatever the coupling returns, the downstream step is identical::

    x_t      = (1 - t) * x0_paired + t * x1_paired
    target_v = x1_paired - x0_paired

Selection is via ``config.coupling`` ("independent" | "ot"), dispatched by ``pair`` below.
"""
import jax
import jax.numpy as jnp


def pair_independent(x0, x1, instance_ids):
    """Independent coupling -- the original flow-matching behavior: every noise sample keeps the
    arbitrary (as-drawn) pairing with its target point. A pure identity, so training is bit-for-bit
    the same as before this pairing was extracted. ``instance_ids`` is ignored."""
    del instance_ids
    return x0, x1


def _ot_reorder_one(x0_i, x1_i, epsilon, n_iters):
    """One instance: entropic-OT (Sinkhorn) match P noise points ``x0_i`` [P, D] to P targets
    ``x1_i`` [P, D] under squared-Euclidean cost, then REORDER the targets so target row j is the
    OT match of source (noise) row j. Noise ``x0`` is left exactly as drawn (its N(0, I) marginal
    is preserved for train/test consistency); only the targets are permuted to sit closer to their
    paired noise, which is what collapses the target-velocity variance.

    Sinkhorn (not Hungarian) because it is differentiable and jittable -- this runs inside the
    jitted train step every step; Hungarian/linear_sum_assignment is an exact but host-side
    O(P^3) callback unsuitable there.
    """
    C = jnp.sum((x0_i[:, None, :] - x1_i[None, :, :]) ** 2, axis=-1)      # [P, P] cost
    K = jnp.exp(-(C - jnp.min(C, axis=1, keepdims=True)) / epsilon)      # row-stabilized kernel
    P = x0_i.shape[0]

    def body(v, _):
        u = 1.0 / (K @ v + 1e-30)
        v = 1.0 / (K.T @ u + 1e-30)
        return v, None

    v, _ = jax.lax.scan(body, jnp.ones((P,)), None, length=n_iters)
    u = 1.0 / (K @ v + 1e-30)
    plan = u[:, None] * K * v[None, :]                                    # [P, P] transport plan
    tgt = jnp.argmax(plan, axis=1)                                        # target matched to row i
    return x1_i[tgt]


def pair_ot(x0, x1, instance_ids, epsilon=0.1, n_iters=100):
    """Minibatch-OT coupling, applied PER INSTANCE (each batch row independently): match this
    instance's noise to its targets with Sinkhorn and reorder the targets accordingly. x0 is
    returned unchanged; x1 is reordered within each row. See _ot_reorder_one."""
    del instance_ids
    x1_paired = jax.vmap(lambda a, b: _ot_reorder_one(a, b, epsilon, n_iters))(x0, x1)
    return x0, x1_paired


def pair(coupling, x0, x1, instance_ids, epsilon, n_iters):
    """Dispatch on ``config.coupling``. Kept as a single call site so every FM.__call__ selects the
    coupling identically. ``coupling`` is a plain Python string (static under jit), so this branches
    at trace time -- no runtime cost, no effect on the independent path's RNG stream."""
    if coupling == "independent":
        return pair_independent(x0, x1, instance_ids)
    if coupling == "ot":
        return pair_ot(x0, x1, instance_ids, epsilon, n_iters)
    raise ValueError(f"unknown config.coupling {coupling!r}; use 'independent' or 'ot'")
