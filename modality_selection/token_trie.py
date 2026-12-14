"""Tokenizer-agnostic constrained decoding over overlapping modality strings."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence


def common_prefix_length(sequences: Sequence[Sequence[int]]) -> int:
    if not sequences:
        raise ValueError("at least one token sequence is required")
    limit = min(map(len, sequences))
    index = 0
    while index < limit and len({sequence[index] for sequence in sequences}) == 1:
        index += 1
    return index


def constrained_decode(
    candidates: Mapping[str, Sequence[int]],
    choose_token: Callable[[tuple[int, ...], tuple[int, ...]], int],
) -> str:
    """Walk a candidate-token trie using ``choose_token(prefix, legal_tokens)``."""
    if not candidates:
        raise ValueError("no candidates")
    active = dict(candidates)
    prefix_len = common_prefix_length(list(active.values()))
    prefix = tuple(next(iter(active.values()))[:prefix_len])
    while len(active) > 1:
        terminal = [name for name, sequence in active.items() if len(sequence) == len(prefix)]
        if terminal:
            # Full spans include </mod>, so no legal sequence should be a strict prefix of another.
            raise ValueError(f"ambiguous terminal token sequence: {terminal}")
        legal = tuple(dict.fromkeys(sequence[len(prefix)] for sequence in active.values()))
        picked = choose_token(prefix, legal)
        if picked not in legal:
            raise ValueError(f"decoder selected illegal token {picked}; legal={legal}")
        active = {
            name: sequence
            for name, sequence in active.items()
            if sequence[len(prefix)] == picked
        }
        prefix = prefix + (picked,)
    return next(iter(active))
