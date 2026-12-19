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
EPOCHS = 5_000
EVAL_EVERY = 500
BATCH_SIZE = 64
BLOCK_SIZE = 256
N_EMBEDDINGS = 384
N_HEADS = 6
N_LAYERS = 6
CHARS_TO_GENERATE = 10_000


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
            VOCAB_SIZE, N_EMBEDDINGS, token_embedding_key
        ),
        "position_embedding_table": init_embedding_table(
            BLOCK_SIZE, N_EMBEDDINGS, position_embedding_key
        ),
        "transformer_blocks": tuple(
            init_transformer_block(N_EMBEDDINGS, N_HEADS, key)
            for key in random.split(block_key, N_LAYERS)
        ),
        "final_layer_norm": init_layer_norm(N_EMBEDDINGS),
        "modelling_head": init_linear(N_EMBEDDINGS, VOCAB_SIZE, modelling_head_key),
    }

    first_moment_estimates = init_moment_estimates(params)
    second_moment_estimates = init_moment_estimates(params)

    epoch_keys = random.split(epoch_key, EPOCHS)
    for epoch in range(EPOCHS):
        train_key, valid_key, dropout_key = random.split(epoch_keys[epoch], 3)

        train_X, train_y = batch_get(train, BATCH_SIZE, BLOCK_SIZE, train_key)
        train_loss, dLs = batch_forward_loss_backward(
            params, train_X, train_y, dropout_key
        )

        params, first_moment_estimates, second_moment_estimates = update_params(
            params, dLs, first_moment_estimates, second_moment_estimates, epoch + 1
        )

        if epoch == 0 or (epoch + 1) % EVAL_EVERY == 0:
            valid_X, valid_y = batch_get(valid, BATCH_SIZE, BLOCK_SIZE, valid_key)
            valid_loss = batch_forward_loss(params, valid_X, valid_y)
            print(
                f"epoch: {epoch + 1}, train loss: {train_loss}, valid loss: {valid_loss}"
            )

    generation = generate(
        params,
        jnp.zeros((1, 1), dtype=train.dtype),
        BLOCK_SIZE,
        CHARS_TO_GENERATE,
        generation_key,
    )
    with open("generation.txt", "x", encoding="utf-8") as f:
        f.write(decode(generation[0].tolist()))
