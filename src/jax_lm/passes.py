import functools

import jax
import jax.numpy as jnp
from jax import random

from jax_lm.loss import batch_cross_entropy_loss


def init_embedding_table(
    key: jax.Array, n_embeddings: int, embedding_dims: int
) -> jax.Array:
    return random.normal(key, shape=(n_embeddings, embedding_dims))


def _forward_embedding_table(embedding_table: jax.Array, X: jax.Array) -> jax.Array:
    return embedding_table[X]


def init_linear(
    key: jax.Array, in_features: int, out_features: int
) -> tuple[jax.Array, jax.Array]:
    # bounds for Kaiming uniform distribution in fan in mode
    w_bound = jnp.sqrt(6 / in_features)
    # bounds for LeCun uniform distribution
    b_bound = 1 / jnp.sqrt(in_features)

    w_key, b_key = random.split(key, 2)
    w = random.uniform(
        w_key, shape=(out_features, in_features), minval=-w_bound, maxval=w_bound
    )
    b = random.uniform(b_key, shape=(out_features,), minval=-b_bound, maxval=b_bound)
    return w, b


def _forward_linear(w: jax.Array, b: jax.Array, X: jax.Array) -> jax.Array:
    return X @ w.T + b


# full forward pass, written only for this architecture thus not portable
@jax.jit
def batch_forward(params: list[jax.Array], X: jax.Array) -> jax.Array:
    _, context_length = X.shape

    token_embedding_table = params[0]
    # shape changes from (batch, context) to (batch, context, embedding dims)
    token_embeddings = _forward_embedding_table(token_embedding_table, X)

    position_embedding_table = params[1]
    # shape changes from (context,) to (context, embedding dims)
    position_embeddings = _forward_embedding_table(
        position_embedding_table, jnp.arange(context_length)
    )
    X = token_embeddings + position_embeddings

    linear_w_1, linear_b_1 = params[2], params[3]
    # shape change from (batch, context, embedding dims) to (batch, context, vocab size)
    logits = _forward_linear(linear_w_1, linear_b_1, X)

    return logits


# full forward pass and loss calculation
def _batch_forward_and_loss(
    params: list[jax.Array], X: jax.Array, y: jax.Array
) -> jax.Array:
    logits = batch_forward(params, X)
    return batch_cross_entropy_loss(logits, y)


@jax.jit
def batch_backward(
    params: list[jax.Array], X: jax.Array, y: jax.Array
) -> tuple[jax.Array, list[jax.Array]]:
    loss, dLs = jax.value_and_grad(_batch_forward_and_loss)(params, X, y)
    return loss, dLs


def _step_generate(
    params: list[jax.Array], buffer: jax.Array, step_util: tuple[jax.Array, jax.Array]
) -> tuple[jax.Array, None]:
    key, i = step_util

    logits = batch_forward(params, buffer)
    # grab the last logits for each sequence of length: context length + generated chars
    last_logits = logits[:, i]

    # retrieve the next character generated and update each end of sequence in the buffer
    next_chars = random.categorical(key, logits=last_logits, axis=-1)
    updated_buffer = buffer.at[:, i + 1].set(next_chars)

    return updated_buffer, None


# max_new_tokens guaranteed to be known at comptime
@jax.jit(static_argnames=("max_new_tokens",))
def generate(
    key: jax.Array, params: list[jax.Array], X: jax.Array, max_new_tokens: int
) -> jax.Array:
    keys = random.split(key, max_new_tokens)

    batch_size, context_length = X.shape
    i = jnp.arange(context_length - 1, context_length - 1 + max_new_tokens)

    buffer = jnp.zeros((batch_size, context_length + max_new_tokens), dtype=X.dtype)
    buffer = buffer.at[:, :context_length].set(X)
    final_buffer, _ = jax.lax.scan(
        functools.partial(_step_generate, params), init=buffer, xs=(keys, i)
    )

    return final_buffer
