import jax
import jax.numpy as jnp


def _cross_entropy_loss(logits: jax.Array, y: jax.Array) -> jax.Array:
    m = jnp.max(logits)
    # numerically stable per sample cross entropy loss as implemented in pytorch
    return -logits[y] + m + jnp.log(jnp.sum(jnp.exp(logits - m)))


# wrapper function to reshape before passing it to actual loss calculations
@jax.jit
def batch_cross_entropy_loss(logits: jax.Array, y: jax.Array) -> jax.Array:
    batch_size, context_length, embedding_dims = logits.shape
    reshaped_logits = logits.reshape(batch_size * context_length, embedding_dims)
    reshaped_y = y.reshape(batch_size * context_length)

    # calculating the loss between the computed logits and the next actual token
    loss = jax.vmap(_cross_entropy_loss)(reshaped_logits, reshaped_y)
    return jnp.mean(loss)
