import functools

import jax
import jax.numpy as jnp

_LR = 3e-4
_BETA_1 = 0.9
_BETA_2 = 0.999
_EPS = 1e-8
_WEIGHT_DECAY = 1e-2


def init_moment_estimates[T](params: T) -> T:
    return jax.tree.map(jnp.zeros_like, params)


def _update_first_moment_estimate(
    first_me: jax.Array, dL: jax.Array, beta_1: float = _BETA_1
) -> jax.Array:
    return beta_1 * first_me + (1 - beta_1) * dL


def _update_second_moment_estimate(
    second_me: jax.Array, dL: jax.Array, beta_2: float = _BETA_2
) -> jax.Array:
    return beta_2 * second_me + (1 - beta_2) * dL**2


def _get_bias_correction(
    me: jax.Array, beta: float, epoch_number: int | jax.Array
) -> jax.Array:
    return me / (1 - beta**epoch_number)


# per param update
def _update_param(
    param: jax.Array,
    first_bias_correction: jax.Array,
    second_bias_correction: jax.Array,
    lr: float = _LR,
    eps: float = _EPS,
    weight_decay: float = _WEIGHT_DECAY,
) -> jax.Array:
    return param - lr * (
        first_bias_correction / (jnp.sqrt(second_bias_correction) + eps)
        + weight_decay * param
    )


# adamw optimizer
@jax.jit
def update_params[T](
    params: T,
    dLs: T,
    first_moment_estimates: T,
    second_moment_estimates: T,
    epoch_number: int | jax.Array,
    lr: float = _LR,
    beta_1: float = _BETA_1,
    beta_2: float = _BETA_2,
    eps: float = _EPS,
    weight_decay: float = _WEIGHT_DECAY,
) -> tuple[T, T, T]:
    # analagous to momentum, helping the model accelerate down consistent slopes and escape shallow minima
    updated_first_moment_estimates = jax.tree.map(
        functools.partial(_update_first_moment_estimate, beta_1=beta_1),
        first_moment_estimates,
        dLs,
    )
    # analagous to per weight learning rate adjustments in RMSprop
    updated_second_moment_estimates = jax.tree.map(
        functools.partial(_update_second_moment_estimate, beta_2=beta_2),
        second_moment_estimates,
        dLs,
    )

    first_bias_corrections = jax.tree.map(
        functools.partial(_get_bias_correction, beta=beta_1, epoch_number=epoch_number),
        updated_first_moment_estimates,
    )
    second_bias_corrections = jax.tree.map(
        functools.partial(_get_bias_correction, beta=beta_2, epoch_number=epoch_number),
        updated_second_moment_estimates,
    )

    updated_params = jax.tree.map(
        functools.partial(_update_param, lr=lr, eps=eps, weight_decay=weight_decay),
        params,
        first_bias_corrections,
        second_bias_corrections,
    )

    return (
        updated_params,
        updated_first_moment_estimates,
        updated_second_moment_estimates,
    )
