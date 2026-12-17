import jax
import jax.numpy as jnp

from jax_lm import BATCH_SIZE, BLOCK_SIZE, VOCAB_SIZE


def _cross_entropy_loss(logits: jax.Array, y: jax.Array) -> jax.Array:
    m = jnp.max(logits)
    # numerically stable per sample cross entropy loss as implemented in pytorch
    return -logits[y] + m + jnp.log(jnp.sum(jnp.exp(logits - m)))


# wrapper function to reshape before passing it to actual loss calculations
@jax.jit
def batch_cross_entropy_loss(logits: jax.Array, y: jax.Array) -> jax.Array:
    reshaped_logits = logits.reshape(BATCH_SIZE * BLOCK_SIZE, VOCAB_SIZE)
    reshaped_y = y.reshape(BATCH_SIZE * BLOCK_SIZE)

    # basically calculating the loss between the computed logits and each next most probable token
    loss = jax.vmap(_cross_entropy_loss)(reshaped_logits, reshaped_y)
    return jnp.mean(loss)
