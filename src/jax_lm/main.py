import jax
import jax.numpy as jnp
from jax import random

with open("data.txt", "r", encoding="utf-8") as f:
    TEXT = f.read()

UNIQUE_CHARS = tuple(sorted(set(TEXT)))
VOCAB_SIZE = len(UNIQUE_CHARS)
STOI = frozendict({char: i for i, char in enumerate(UNIQUE_CHARS)})
ITOS = frozendict({i: char for i, char in enumerate(UNIQUE_CHARS)})
BLOCK_SIZE = 8  # context length
BATCH_SIZE = 4


def encode(text: str) -> list[int]:
    return [STOI[char] for char in text]


def decode(embeddings: list[int]) -> str:
    return "".join([ITOS[num] for num in embeddings])


def train_valid_split(
    embeddings: jax.Array, valid_ratio: float
) -> tuple[jax.Array, jax.Array]:
    valid_size = int(valid_ratio * len(embeddings))
    return embeddings[valid_size:], embeddings[:valid_size]


def get_x_sample(data: jax.Array, start: jax.Array) -> jax.Array:
    # can't use standard python slice index here since start isn't comptime known
    return jax.lax.dynamic_slice(data, (start,), (BLOCK_SIZE,))


def get_y_sample(data: jax.Array, start: jax.Array) -> jax.Array:
    # same here
    return jax.lax.dynamic_slice(data, (start + 1,), (BLOCK_SIZE,))


batch_get_x_sample = jax.vmap(get_x_sample, in_axes=(None, 0))
batch_get_y_sample = jax.vmap(get_y_sample, in_axes=(None, 0))


def get_batch(data: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    start = random.randint(
        key, shape=(BATCH_SIZE,), minval=0, maxval=len(data) - BLOCK_SIZE
    )
    X = batch_get_x_sample(data, start)
    y = batch_get_y_sample(data, start)

    # X are the training inputs and y are the desired next token in the sequence
    return X, y


def init_embedding(n_embeddings: int, embedding_dims: int, key: jax.Array) -> jax.Array:
    return random.normal(key, shape=(n_embeddings, embedding_dims))


def forward_embedding(embedding: jax.Array, i: jax.Array) -> jax.Array:
    # since i is 2d, this operation replaces every element in i with its corresponding table lookup
    # the elements in each table lookup are the logits (raw scores) in terms of being the next token
    return embedding[i]


def sample_cross_entropy_loss(yc: jax.Array, y: jax.Array) -> jax.Array:
    m = jnp.max(yc)
    # numerically stable per sample cross entropy loss as implemented in pytorch
    return -yc[y] + m + jnp.log(jnp.sum(jnp.exp(yc - m)))


batch_cross_entropy_loss = jax.vmap(sample_cross_entropy_loss)


# wrapper function to reshape before passing it to actual loss calculations
def cross_entropy_loss(yc: jax.Array, y: jax.Array) -> jax.Array:
    # basically calculating the loss between the computed logits and each next most probable token
    reshaped_yc = yc.reshape(BATCH_SIZE * BLOCK_SIZE, VOCAB_SIZE)
    reshaped_y = y.reshape(BATCH_SIZE * BLOCK_SIZE)

    loss = batch_cross_entropy_loss(reshaped_yc, reshaped_y)
    return jnp.mean(loss)


if __name__ == "__main__":
    embeddings = encode(TEXT)

    data = jnp.array(embeddings)
    train, valid = train_valid_split(data, 0.1)

    X, y = get_batch(train, random.PRNGKey(0))

    embedding = init_embedding(VOCAB_SIZE, VOCAB_SIZE, random.PRNGKey(0))
    yc = forward_embedding(embedding, X)
    loss = cross_entropy_loss(yc, y)
