import jax
from jax import random

with open("data.txt", "r", encoding="utf-8") as f:
    TEXT = f.read()

_UNIQUE_CHARS = tuple(sorted(set(TEXT)))
VOCAB_SIZE = len(_UNIQUE_CHARS)
_STOI = frozendict({char: i for i, char in enumerate(_UNIQUE_CHARS)})
_ITOS = frozendict({i: char for i, char in enumerate(_UNIQUE_CHARS)})


def encode(text: str) -> list[int]:
    return [_STOI[char] for char in text]


def decode(embeddings: list[int]) -> str:
    return "".join([_ITOS[num] for num in embeddings])


def train_valid_split(
    embeddings: jax.Array, valid_ratio: float
) -> tuple[jax.Array, jax.Array]:
    valid_size = int(valid_ratio * len(embeddings))
    return embeddings[valid_size:], embeddings[:valid_size]


def _get_x(data: jax.Array, start: jax.Array, context_length: int) -> jax.Array:
    # can't use standard python slice index here since start isn't comptime known
    return jax.lax.dynamic_slice(
        data, start_indices=(start,), slice_sizes=(context_length,)
    )


def _get_y(data: jax.Array, start: jax.Array, context_length: int) -> jax.Array:
    # same here
    return jax.lax.dynamic_slice(
        data, start_indices=(start + 1,), slice_sizes=(context_length,)
    )


@jax.jit(static_argnames=("batch_size", "context_length"))
def batch_get(
    key: jax.Array, data: jax.Array, batch_size: int, context_length: int
) -> tuple[jax.Array, jax.Array]:
    start = random.randint(
        key, shape=(batch_size,), minval=0, maxval=len(data) - context_length
    )
    X = jax.vmap(_get_x, in_axes=(None, 0, None))(data, start, context_length)
    y = jax.vmap(_get_y, in_axes=(None, 0, None))(data, start, context_length)

    # X are the training inputs and y are the desired next token in the sequence
    return X, y
