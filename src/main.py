import jax.numpy as jnp
from jax import random

from jax_lm import TEXT, VOCAB_SIZE, batch_get, decode, encode, train_valid_split
from jax_lm.optim import batch_update, init_mes
from jax_lm.passes import batch_backward, generate, init_embedding

if __name__ == "__main__":
    embeddings = encode(TEXT)
    embeddings_arr = jnp.array(embeddings)
    train, valid = train_valid_split(embeddings_arr, 0.1)

    keys = random.split(random.PRNGKey(0), 3)

    embedding_table = init_embedding(VOCAB_SIZE, VOCAB_SIZE, keys[0])
    params = [embedding_table]

    first_mes = init_mes(params)
    second_mes = init_mes(params)

    epochs = 30_000
    epoch_keys = random.split(keys[1], epochs)
    for epoch in range(epochs):
        X, y = batch_get(train, epoch_keys[epoch])
        loss, dLs = batch_backward(params, X, y)
        params, first_mes, second_mes = batch_update(
            params, dLs, first_mes, second_mes, jnp.array(epoch + 1)
        )

    generation = generate(params, jnp.zeros((1, 1), dtype=train.dtype), 100, keys[2])
    print(decode(generation[0].tolist()))
