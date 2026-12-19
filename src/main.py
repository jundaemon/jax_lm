import jax.numpy as jnp
from jax import random

from jax_lm import TEXT, VOCAB_SIZE, batch_get, decode, encode, train_valid_split
from jax_lm.optim import init_moment_estimates, update_params
from jax_lm.passes import (
    batch_forward_loss,
    batch_forward_loss_backward,
    generate,
    init_embedding_table,
    init_layer_norm,
    init_linear,
    init_transformer_block,
)

SEED = 0
VALID_RATIO = 0.1
EPOCHS = 30_000
BATCH_SIZE = 4
BLOCK_SIZE = 8
N_EMBEDDINGS = 32
HEADS = 4

if __name__ == "__main__":
    embeddings = encode(TEXT)
    embeddings_arr = jnp.array(embeddings)
    train, valid = train_valid_split(embeddings_arr, VALID_RATIO)

    (
        token_embedding_key,
        position_embedding_key,
        block_key,
        modelling_head_key,
        epoch_key,
        generation_key,
    ) = random.split(random.PRNGKey(SEED), num=6)

    params = {
        "token_embedding_table": init_embedding_table(
            token_embedding_key, VOCAB_SIZE, N_EMBEDDINGS
        ),
        "position_embedding_table": init_embedding_table(
            position_embedding_key, BLOCK_SIZE, N_EMBEDDINGS
        ),
        "transformer_blocks": tuple(
            init_transformer_block(key, N_EMBEDDINGS, HEADS)
            for key in random.split(block_key, 3)
        ),
        "final_layer_norm": init_layer_norm(N_EMBEDDINGS),
        "modelling_head": init_linear(modelling_head_key, N_EMBEDDINGS, VOCAB_SIZE),
    }

    first_moment_estimates = init_moment_estimates(params)
    second_moment_estimates = init_moment_estimates(params)

    epoch_keys = random.split(epoch_key, EPOCHS)
    for epoch in range(EPOCHS):
        train_key, valid_key = random.split(epoch_keys[epoch], 2)

        train_X, train_y = batch_get(train_key, train, BATCH_SIZE, BLOCK_SIZE)
        train_loss, dLs = batch_forward_loss_backward(params, train_X, train_y)

        params, first_moment_estimates, second_moment_estimates = update_params(
            params, dLs, first_moment_estimates, second_moment_estimates, epoch + 1
        )

        valid_X, valid_y = batch_get(valid_key, valid, BATCH_SIZE, BLOCK_SIZE)
        valid_loss = batch_forward_loss(params, valid_X, valid_y)

        print(f"train loss: {train_loss}, valid loss: {valid_loss}")

    generation = generate(
        generation_key, params, jnp.zeros((1, 1), dtype=train.dtype), BLOCK_SIZE, 500
    )
    print(decode(generation[0].tolist()))
