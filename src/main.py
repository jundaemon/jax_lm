import jax.numpy as jnp
from jax import random

from jax_lm import TEXT, VOCAB_SIZE, batch_get, decode, encode, train_valid_split
from jax_lm.optim import batch_update, init_mes
from jax_lm.passes import (
    batch_backward,
    batch_forward_and_loss,
    generate,
    init_embedding_table,
    init_linear,
    init_multihead_attention,
)

SEED = 0
VALID_RATIO = 0.1
EPOCHS = 30_000
BATCH_SIZE = 4
BLOCK_SIZE = 8
EMBEDDING_DIMS = 32
HEADS = 4
HEAD_SIZE = 32

if __name__ == "__main__":
    embeddings = encode(TEXT)
    embeddings_arr = jnp.array(embeddings)
    train, valid = train_valid_split(embeddings_arr, VALID_RATIO)

    keys = random.split(random.PRNGKey(SEED), num=7)

    # fmt: off
    token_embedding_table = init_embedding_table(keys[0], VOCAB_SIZE, EMBEDDING_DIMS)
    position_embedding_table = init_embedding_table(keys[1], BLOCK_SIZE, EMBEDDING_DIMS)
    multihead_attention = init_multihead_attention(keys[2], EMBEDDING_DIMS, HEADS, HEAD_SIZE)
    ffnn = init_linear(keys[3], HEAD_SIZE, EMBEDDING_DIMS) # there will be a relu after this
    modelling_head = init_linear(keys[4], EMBEDDING_DIMS, VOCAB_SIZE)
    # fmt: on

    params = (
        token_embedding_table,
        position_embedding_table,
        *multihead_attention,
        *ffnn,
        *modelling_head,
    )
    first_mes = init_mes(params)
    second_mes = init_mes(params)

    epoch_keys = random.split(keys[5], EPOCHS)
    for epoch in range(EPOCHS):
        train_key, valid_key = random.split(epoch_keys[epoch], 2)

        train_X, train_y = batch_get(train_key, train, BATCH_SIZE, BLOCK_SIZE)
        train_loss, dLs = batch_backward(params, train_X, train_y)
        params, first_mes, second_mes = batch_update(
            params, dLs, first_mes, second_mes, epoch + 1
        )

        valid_X, valid_y = batch_get(valid_key, valid, BATCH_SIZE, BLOCK_SIZE)
        valid_loss = batch_forward_and_loss(params, valid_X, valid_y)

        print(f"train loss: {train_loss}, valid loss: {valid_loss}")

    generation = generate(
        keys[6], params, jnp.zeros((1, 1), dtype=train.dtype), BLOCK_SIZE, 500
    )
    print(decode(generation[0].tolist()))
