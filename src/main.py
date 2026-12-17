import jax.numpy as jnp
from jax import random

from jax_lm import TEXT, VOCAB_SIZE, batch_get, decode, encode, train_valid_split
from jax_lm.optim import batch_update, init_mes
from jax_lm.passes import batch_backward, generate, init_embedding_table, init_linear

SEED = 0
VALID_RATIO = 0.1
EMBEDDING_DIMS = 32
EPOCHS = 30_000
BATCH_SIZE = 4
CONTEXT_LENGTH = 8

if __name__ == "__main__":
    embeddings = encode(TEXT)
    embeddings_arr = jnp.array(embeddings)
    train, valid = train_valid_split(embeddings_arr, VALID_RATIO)

    keys = random.split(random.PRNGKey(SEED), num=5)

    # fmt: off
    token_embedding_table = init_embedding_table(keys[0], VOCAB_SIZE, EMBEDDING_DIMS)
    position_embedding_table = init_embedding_table(keys[1], CONTEXT_LENGTH, EMBEDDING_DIMS)
    lm_head = init_linear(keys[2], EMBEDDING_DIMS, VOCAB_SIZE)
    # fmt: on

    params = [
        token_embedding_table,
        position_embedding_table,
        *lm_head,
    ]
    first_mes = init_mes(params)
    second_mes = init_mes(params)

    epoch_keys = random.split(keys[3], EPOCHS)
    for epoch in range(EPOCHS):
        X, y = batch_get(epoch_keys[epoch], train, BATCH_SIZE, CONTEXT_LENGTH)

        loss, dLs = batch_backward(params, X, y)

        params, first_mes, second_mes = batch_update(
            params, dLs, first_mes, second_mes, jnp.array(epoch + 1)
        )

    generation = generate(keys[4], params, jnp.zeros((1, 1), dtype=train.dtype), 100)
    print(decode(generation[0].tolist()))
