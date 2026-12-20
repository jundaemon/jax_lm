import functools

import jax
import jax.numpy as jnp
from jax import random

from jax_lm.loss import batch_cross_entropy_loss

_EPS = 1e-5
_P = 0.5


def init_embedding_table(
    embedding_dims: int, n_embeddings: int, key: jax.Array
) -> jax.Array:
    embedding_table = random.normal(key, shape=(embedding_dims, n_embeddings))
    return embedding_table


def _forward_embedding_table(embedding_table: jax.Array, X: jax.Array) -> jax.Array:
    embeddings = embedding_table[X]
    return embeddings


def _forward_dropout(
    X: jax.Array, p: float = _P, key: jax.Array | None = None
) -> jax.Array:
    if key is None or p == 0:
        return X

    mask = random.bernoulli(key, p=1 - p, shape=X.shape)
    out = jnp.where(mask, X / (1 - p), 0)

    return out


def init_linear(
    in_features: int, out_features: int, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    # bounds for Kaiming uniform distribution in fan in mode
    W_bound = jnp.sqrt(6 / in_features)
    # bounds for LeCun uniform distribution
    b_bound = 1 / jnp.sqrt(in_features)
    W_key, b_key = random.split(key, 2)

    W = random.uniform(
        W_key, shape=(out_features, in_features), minval=-W_bound, maxval=W_bound
    )
    b = random.uniform(b_key, shape=(out_features,), minval=-b_bound, maxval=b_bound)

    return W, b


def _forward_linear(X: jax.Array, W: jax.Array, b: int | jax.Array) -> jax.Array:
    z = X @ W.T + b
    return z


def _init_self_attention_head(
    n_embeddings: int, head_size: int, key: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    bound = jnp.sqrt(6 / n_embeddings)
    KW_key, QW_key, VW_key = random.split(key, 3)

    KW = random.uniform(
        KW_key, shape=(head_size, n_embeddings), minval=-bound, maxval=bound
    )
    QW = random.uniform(
        QW_key, shape=(head_size, n_embeddings), minval=-bound, maxval=bound
    )
    VW = random.uniform(
        VW_key, shape=(head_size, n_embeddings), minval=-bound, maxval=bound
    )

    return KW, QW, VW


def _forward_self_attention_head(
    tril: jax.Array,
    X: jax.Array,
    KW: jax.Array,
    QW: jax.Array,
    VW: jax.Array,
    p: float = _P,
    key: jax.Array | None = None,
) -> jax.Array:
    # represents what each token contains
    K = _forward_linear(X, KW, 0)
    # represents what each token is looking for in other tokens
    Q = _forward_linear(X, QW, 0)
    # the information each token conveys if another pays attention to it
    V = _forward_linear(X, VW, 0)

    _, block_size, head_size = K.shape
    AW = Q @ K.mT / jnp.sqrt(head_size)
    AW = jnp.where(tril[:block_size, :block_size] == 0, -jnp.inf, AW)
    AW = jax.nn.softmax(AW, axis=-1)
    AW = _forward_dropout(AW, p, key)

    # AW at this point is of shape (batch_size, block_size, block_size)
    # each row sums to 1 and tells each token how much weight to assign to itself and past tokens
    A = AW @ V  # (batch_size, block_size, head_size)

    return A


def _init_multihead_attention(
    n_embeddings: int, heads: int, key: jax.Array
) -> tuple[jax.Array, ...]:
    head_key, projection_key = random.split(key, 2)
    head_keys = random.split(head_key, heads)
    head_size = n_embeddings // heads

    attention_head_params = jax.vmap(
        _init_self_attention_head, in_axes=(None, None, 0)
    )(n_embeddings, head_size, head_keys)
    projection_params = init_linear(n_embeddings, n_embeddings, projection_key)

    return (*attention_head_params, *projection_params)


def _forward_multihead_attention(
    tril: jax.Array,
    X: jax.Array,
    KWs: jax.Array,
    QWs: jax.Array,
    VWs: jax.Array,
    projection_W: jax.Array,
    projection_b: jax.Array,
    p: float = _P,
    key: jax.Array | None = None,
) -> jax.Array:
    batch_size, block_size, _ = X.shape
    n_heads, _, _ = KWs.shape

    if key is not None:
        self_attention_dropout_key, final_dropout_key = random.split(key, 2)
        self_attention_dropout_keys = random.split(self_attention_dropout_key, n_heads)
    else:
        self_attention_dropout_keys, final_dropout_key = None, None

    As = jax.vmap(
        _forward_self_attention_head,
        in_axes=(None, None, 0, 0, 0, None, 0),
        out_axes=2,
    )(tril, X, KWs, QWs, VWs, p, self_attention_dropout_keys)
    As = As.reshape(batch_size, block_size, -1)

    projection_out = _forward_linear(As, projection_W, projection_b)
    projection_out = _forward_dropout(projection_out, p, final_dropout_key)

    return projection_out


# only writing for 1d shapes, which is all I need in this context
def init_layer_norm(normalized_shape: int) -> tuple[jax.Array, jax.Array]:
    gamma = jnp.ones(normalized_shape)
    beta = jnp.zeros(normalized_shape)
    return gamma, beta


def _forward_layer_norm(
    X: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = _EPS
) -> jax.Array:
    mean = jnp.mean(X, axis=-1, keepdims=True)
    var = jnp.var(X, axis=-1, keepdims=True)
    y = (X - mean) / jnp.sqrt(var + eps) * gamma + beta

    return y


def init_transformer_block(
    n_embeddings: int, heads: int, key: jax.Array
) -> tuple[jax.Array, ...]:
    multihead_attention_key, layer_1_key, layer_2_key = random.split(key, 3)

    multihead_attention_params = _init_multihead_attention(
        n_embeddings, heads, multihead_attention_key
    )
    layer_1_params = init_linear(n_embeddings, 4 * n_embeddings, layer_1_key)
    layer_2_params = init_linear(4 * n_embeddings, n_embeddings, layer_2_key)
    layer_norm_1_params = init_layer_norm(n_embeddings)
    layer_norm_2_params = init_layer_norm(n_embeddings)

    return (
        *multihead_attention_params,
        *layer_1_params,
        *layer_2_params,
        *layer_norm_1_params,
        *layer_norm_2_params,
    )


# fmt: off
def _forward_transformer_block(
    tril: jax.Array,
    X: jax.Array,
    params: tuple[jax.Array, ...],
    eps: float = _EPS,
    p: float = _P,
    key: jax.Array | None = None,
) -> jax.Array:
    (
        KWs,
        QWs,
        VWs,
        projection_W,
        projection_b,
        layer_1_W,
        layer_1_b,
        layer_2_W,
        layer_2_b,
        layer_norm_1_gamma,
        layer_norm_1_beta,
        layer_norm_2_gamma,
        layer_norm_2_beta,
    ) = params

    multihead_attention_dropout_key, final_dropout_key = (
        random.split(key, 2) if key is not None else (None, None)
    )

    residual_stream = X
    prenorm_1 = _forward_layer_norm(
        residual_stream, layer_norm_1_gamma, layer_norm_1_beta, eps
    )  # (batch_size, block_size, n_embeddings)

    residual_stream = residual_stream + _forward_multihead_attention(
        tril, prenorm_1, KWs, QWs, VWs, projection_W, projection_b, p, multihead_attention_dropout_key
    )  # (batch_size, block_size, n_embeddings)

    prenorm_2 = _forward_layer_norm(
        residual_stream, layer_norm_2_gamma, layer_norm_2_beta, eps
    )  # (batch_size, block_size, n_embeddings)

    ffnn_out = _forward_linear(
        prenorm_2, layer_1_W, layer_1_b
    )  # (batch_size, block_size, 4 * n_embeddings)
    ffnn_out = jax.nn.relu(ffnn_out)
    ffnn_out = _forward_linear(
        ffnn_out, layer_2_W, layer_2_b
    )  # (batch_size, block_size, n_embeddings)
    ffnn_out = _forward_dropout(ffnn_out, p, final_dropout_key)

    # forking off in each operation creates the residual connection
    residual_stream += ffnn_out

    return residual_stream
# fmt: on


# full forward pass, written only for this architecture thus not portable
def _batch_forward(
    params: dict, X: jax.Array, key: jax.Array | None = None
) -> jax.Array:
    _, block_size = X.shape

    token_embedding_table = params["token_embedding_table"]
    token_embeddings = _forward_embedding_table(
        token_embedding_table, X
    )  # (batch_size, block_size, n_embeddings)

    position_embedding_table = params["position_embedding_table"]
    position_embeddings = _forward_embedding_table(
        position_embedding_table, jnp.arange(block_size)
    )  # (batch_size, block_size, n_embeddings)

    residual_stream = token_embeddings + position_embeddings

    all_block_params = params["transformer_blocks"]
    dropout_keys = random.split(key, len(all_block_params)) if key is not None else None
    tril = jnp.tril(jnp.ones((block_size, block_size)))
    for i, block_params in enumerate(all_block_params):
        residual_stream = _forward_transformer_block(
            tril,
            residual_stream,
            block_params,
            key=dropout_keys[i] if dropout_keys is not None else None,
        )

    final_layer_norm_gamma, final_layer_norm_beta = params["final_layer_norm"]
    postnorm = _forward_layer_norm(
        residual_stream, final_layer_norm_gamma, final_layer_norm_beta
    )  # (batch_size, block_size, n_embeddings)

    modelling_head_w, modelling_head_b = params["modelling_head"]
    logits = _forward_linear(
        postnorm, modelling_head_w, modelling_head_b
    )  # (batch_size, n_embeddings, vocab_size)

    return logits


# batched forward pass and loss calculation
@jax.jit
def batch_forward_loss(
    params: dict, X: jax.Array, y: jax.Array, key: jax.Array | None = None
) -> jax.Array:
    logits = _batch_forward(params, X, key)
    loss = batch_cross_entropy_loss(logits, y)
    return loss


# batched forward pass, loss calculation and backward pass
@jax.jit
def batch_forward_loss_backward[T](
    params: T, X: jax.Array, y: jax.Array, key: jax.Array | None = None
) -> tuple[jax.Array, T]:
    loss, dLs = jax.value_and_grad(batch_forward_loss)(params, X, y, key)
    return loss, dLs


# fmt: off
def _step_generate(
    params: dict,
    block_size: int,
    buffer: jax.Array,
    step_util: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, None]:
    key, i = step_util
    batch_size, _ = buffer.shape # the block size here is dynamic so I actually have to pass it in

    # only start increasing the start index once the occupied buffer starts getting larger than block size
    start_i = jnp.maximum(0, i - block_size + 1)
    window = jax.lax.dynamic_slice(
        buffer, start_indices=(0, start_i), slice_sizes=(batch_size, block_size)
    )

    logits = _batch_forward(params, window)
    last_logits = logits[:, i - start_i]

    next_chars = random.categorical(key, logits=last_logits, axis=-1)
    updated_buffer = buffer.at[:, i + 1].set(next_chars)

    return updated_buffer, None


@jax.jit(static_argnames=("block_size", "max_new_tokens"))
def generate(
    params: dict,
    start: jax.Array,
    block_size: int,
    max_new_tokens: int,
    key: jax.Array,
) -> jax.Array:
    batch_size, start_size = start.shape
    keys = random.split(key, max_new_tokens)
    is_ = jnp.arange(start_size - 1, start_size - 1 + max_new_tokens)

    total_length = start_size + max_new_tokens
    # putting a max here so dynamic_slice in _step_generate doesn't read out of bounds on short generations
    buffer = jnp.zeros((batch_size, max(total_length, block_size)), dtype=start.dtype)
    buffer = buffer.at[:, :start_size].set(start)

    final_buffer, _ = jax.lax.scan(
        functools.partial(_step_generate, params, block_size),
        init=buffer,
        xs=(keys, is_),
    )

    return final_buffer[:, :total_length]
# fmt: on
