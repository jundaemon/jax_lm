import functools

import jax
import jax.numpy as jnp

_LR = 1e-3
_BETA_1 = 0.9
_BETA_2 = 0.999
_EPS = 1e-8
_WEIGHT_DECAY = 1e-2


# mes is slang for moment estimates, btw
def init_mes(params: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return jax.tree.map(jnp.zeros_like, params)


def _update_first_me(
    first_me: jax.Array, dL: jax.Array, beta_1: float = _BETA_1
) -> jax.Array:
    return beta_1 * first_me + (1 - beta_1) * dL


def _update_second_me(
    second_me: jax.Array, dL: jax.Array, beta_2: float = _BETA_2
) -> jax.Array:
    return beta_2 * second_me + (1 - beta_2) * dL**2


# corr is slang for correction, btw
def _calc_bias_corr(
    me: jax.Array, beta: float, epoch_number: int | jax.Array
) -> jax.Array:
    return me / (1 - beta**epoch_number)


# per param update
def _update_param(
    param: jax.Array,
    first_bias_corr: jax.Array,
    second_bias_corr: jax.Array,
    lr: float = _LR,
    eps: float = _EPS,
    weight_decay: float = _WEIGHT_DECAY,
) -> jax.Array:
    return param - lr * (
        first_bias_corr / (jnp.sqrt(second_bias_corr) + eps) + weight_decay * param
    )


# adamw optimizer
@jax.jit
def batch_update(
    params: tuple[jax.Array, ...],
    dLs: tuple[jax.Array, ...],
    first_mes: tuple[jax.Array, ...],
    second_mes: tuple[jax.Array, ...],
    epoch_number: int | jax.Array,
    lr: float = _LR,
    beta_1: float = _BETA_1,
    beta_2: float = _BETA_2,
    eps: float = _EPS,
    weight_decay: float = _WEIGHT_DECAY,
) -> tuple[tuple[jax.Array], tuple[jax.Array], tuple[jax.Array]]:
    # analagous to momentum, helping the model accelerate down consistent updates and escape shallow minima
    updated_first_mes = jax.tree.map(
        functools.partial(_update_first_me, beta_1=beta_1), first_mes, dLs
    )
    # analagous to per weight learning rate adjustments in RMSprop
    updated_second_mes = jax.tree.map(
        functools.partial(_update_second_me, beta_2=beta_2), second_mes, dLs
    )

    first_bias_corrs = jax.tree.map(
        functools.partial(_calc_bias_corr, beta=beta_1, epoch_number=epoch_number),
        updated_first_mes,
    )
    second_bias_corrs = jax.tree.map(
        functools.partial(_calc_bias_corr, beta=beta_2, epoch_number=epoch_number),
        updated_second_mes,
    )

    updated_params = jax.tree.map(
        functools.partial(_update_param, lr=lr, eps=eps, weight_decay=weight_decay),
        params,
        first_bias_corrs,
        second_bias_corrs,
    )

    return updated_params, updated_first_mes, updated_second_mes
