import functools

import jax
import jax.numpy as jnp
from jax import random

from jax_lm import BATCH_SIZE, BLOCK_SIZE
from jax_lm.loss import batch_cross_entropy_loss


def init_embedding(n_embeddings: int, embedding_dims: int, key: jax.Array) -> jax.Array:
    return random.normal(key, shape=(n_embeddings, embedding_dims))


# full forward pass
@jax.jit
def batch_forward(params: list[jax.Array], X: jax.Array) -> jax.Array:
    # since X is 2d, this operation replaces every element in X with its corresponding table lookup
    # the elements in each table lookup are the logits (raw scores) in terms of being the next token
    embedding = params[0]
    logits = embedding[X]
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
    # grab the last logits for each sequence of length (context length + generated chars)
    last_logits = logits[:, i]

    # retrieve the next character generated and update each end of sequence in the buffer
    next_chars = random.categorical(key, logits=last_logits, axis=-1)
    updated_buffer = buffer.at[:, i + 1].set(next_chars)

    return updated_buffer, None


# max_new_tokens guaranteed to be known at comptime
@jax.jit(static_argnames=("max_new_tokens",))
def generate(
    params: list[jax.Array], X: jax.Array, max_new_tokens: int, key: jax.Array
) -> jax.Array:
    keys = random.split(key, max_new_tokens)
    i = jnp.arange(BLOCK_SIZE - 1, BLOCK_SIZE - 1 + max_new_tokens)

    buffer = jnp.zeros((BATCH_SIZE, BLOCK_SIZE + max_new_tokens), dtype=X.dtype)
    buffer = buffer.at[:, :BLOCK_SIZE].set(X)
    final_buffer, _ = jax.lax.scan(
        functools.partial(_step_generate, params), init=buffer, xs=(keys, i)
    )

    return final_buffer
