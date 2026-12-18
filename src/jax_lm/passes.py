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


def _forward_linear(X: jax.Array, w: jax.Array, b: int | jax.Array) -> jax.Array:
    return X @ w.T + b


def _init_self_attention_head(
    key: jax.Array, embedding_dims: int, head_size: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    bound = jnp.sqrt(6 / embedding_dims)
    kw_key, qw_key, vw_key = random.split(key, 3)

    kw = random.uniform(
        kw_key, shape=(head_size, embedding_dims), minval=-bound, maxval=bound
    )
    qw = random.uniform(
        qw_key, shape=(head_size, embedding_dims), minval=-bound, maxval=bound
    )
    vw = random.uniform(
        vw_key, shape=(head_size, embedding_dims), minval=-bound, maxval=bound
    )

    return kw, qw, vw


def _forward_self_attention_head(
    tril: jax.Array, X: jax.Array, kw: jax.Array, qw: jax.Array, vw: jax.Array
) -> jax.Array:
    # represents what each token contains
    k = _forward_linear(X, kw, 0)
    # represents what each token is looking for in other tokens
    q = _forward_linear(X, qw, 0)
    # the information each token conveys if another pays attention to it
    v = _forward_linear(X, vw, 0)

    _, block_size, head_size = k.shape
    aw = q @ k.mT / jnp.sqrt(head_size)
    aw = jnp.where(tril[:block_size, :block_size] == 0, -jnp.inf, aw)
    aw = jax.nn.softmax(aw, axis=-1)

    # aw at this point is of shape (batch_size, block_size, block_size)
    # each row sums to 1 and tells each token how much weight to assign to itself and past tokens
    return aw @ v  # (batch_size, block_size, embedding_dims)


def _init_multihead_attention(
    key: jax.Array, embedding_dims: int, heads: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    head_key, projection_key = random.split(key, 2)
    head_keys = random.split(head_key, heads)
    head_size = embedding_dims // heads

    ah_params = jax.vmap(_init_self_attention_head, in_axes=(0, None, None))(
        head_keys, embedding_dims, head_size
    )
    proj_params = init_linear(projection_key, embedding_dims, embedding_dims)

    return (*ah_params, *proj_params)


def _forward_multihead_attention(
    tril: jax.Array,
    X: jax.Array,
    kws: jax.Array,
    qws: jax.Array,
    vws: jax.Array,
    proj_w: jax.Array,
    proj_b: jax.Array,
) -> jax.Array:
    batch_size, block_size, _ = X.shape

    weighted_avg = jax.vmap(
        _forward_self_attention_head,
        in_axes=(None, None, 0, 0, 0),
        out_axes=2,
    )(tril, X, kws, qws, vws)
    weighted_avg = weighted_avg.reshape(batch_size, block_size, -1)

    return _forward_linear(weighted_avg, proj_w, proj_b)


def init_transformer_block(
    key: jax.Array, embedding_dims: int, heads: int
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    mha_key, layer_1_key, layer_2_key = random.split(key, 3)
    mha_params = _init_multihead_attention(mha_key, embedding_dims, heads)
    layer_1_params = init_linear(layer_1_key, embedding_dims, 4 * embedding_dims)
    layer_2_params = init_linear(layer_2_key, 4 * embedding_dims, embedding_dims)

    return (*mha_params, *layer_1_params, *layer_2_params)


def _forward_transformer_block(
    tril: jax.Array,
    X: jax.Array,
    params: tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ],
) -> jax.Array:
    kws, qws, vws, proj_w, proj_b, layer_1_w, layer_1_b, layer_2_w, layer_2_b = params

    residual_stream = X + _forward_multihead_attention(
        tril, X, kws, qws, vws, proj_w, proj_b
    )  # (batch_size, block_size, embedding_dims)

    ffnn_out = _forward_linear(
        residual_stream, layer_1_w, layer_1_b
    )  # (batch_size, block_size, 4 * embedding_dims)
    ffnn_out = jax.nn.relu(ffnn_out)

    ffnn_out = _forward_linear(
        ffnn_out, layer_2_w, layer_2_b
    )  # (batch_size, block_size, embedding_dims)

    # forking off in each operation creates the residual connection
    return residual_stream + ffnn_out


# full forward pass, written only for this architecture thus not portable
@jax.jit
def batch_forward(params: frozendict, X: jax.Array) -> jax.Array:
    _, block_size = X.shape

    token_embedding_table = params["token_embedding_table"]
    token_embeddings = _forward_embedding_table(
        token_embedding_table, X
    )  # (batch_size, block_size, embedding_dims)

    position_embedding_table = params["position_embedding_table"]
    position_embeddings = _forward_embedding_table(
        position_embedding_table, jnp.arange(block_size)
    )  # (batch_size, block_size, embedding_dims)

    residual_stream = token_embeddings + position_embeddings
    tril = jnp.tril(jnp.ones((block_size, block_size)))

    block_params = params["transformer_blocks"]
    for block_param in block_params:
        residual_stream = _forward_transformer_block(tril, residual_stream, block_param)

    modelling_head_w, modelling_head_b = params["modelling_head"]
    logits = _forward_linear(
        residual_stream, modelling_head_w, modelling_head_b
    )  # (batch_size, embedding_dims, vocab_size)

    return logits


# batched forward pass and loss calculation
def batch_forward_and_loss(params: frozendict, X: jax.Array, y: jax.Array) -> jax.Array:
    logits = batch_forward(params, X)

    return batch_cross_entropy_loss(logits, y)


# batched forward pass, loss calculation and backward pass
@jax.jit
def batch_backward[T](params: T, X: jax.Array, y: jax.Array) -> tuple[jax.Array, T]:
    loss, dLs = jax.value_and_grad(batch_forward_and_loss)(params, X, y)

    return loss, dLs


def generate(
    key: jax.Array,
    params: frozendict,
    start: jax.Array,
    block_size: int,
    max_new_tokens: int,
) -> jax.Array:
    keys = random.split(key, max_new_tokens)
    generation = start

    for i in range(max_new_tokens):
        cropped_generation = generation[:, -block_size:]
        logits = batch_forward(params, cropped_generation)
        last_logits = logits[:, -1, :]

        next_chars = random.categorical(keys[i], logits=last_logits, axis=-1)
        generation = jnp.concat((generation, next_chars[:, None]), axis=1)

    return generation
