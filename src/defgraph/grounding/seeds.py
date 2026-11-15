"""Seeds of the random generators, derived from the main seed.

Nothing here reads or writes a file (docs/grounding.md §2). Every
random generator of the stage gets its own seed, derived from the main
seed and its role (for a Markov chain: the graph, the grounding share, the
chain number and the attempt number). The derivation hashes them with
SHA-256, so that a seed is the same on every system and in every process,
which Python's hash() does not promise, and so that no two roles share a
generator.
"""

from __future__ import annotations

import hashlib

# Seeds stay below 2^63, so that they fit numpy's and random's integers.
SEED_BITS = 63


def derive_seed(main_seed: int, role: tuple[str | int, ...]) -> int:
    """Derive the seed of one random generator.

    Parameters
    ----------
    main_seed
        The main seed given on the command line.
    role
        What the generator is for, such as ("jwn/all/L1", "penalty_8",
        "chain", 3, "attempt", 1). Each part is written with repr(), so
        that the number 3 and the text "3" give different seeds.

    Returns
    -------
    int
        A seed from 0 to 2^63 - 1.
    """
    text = repr(main_seed)
    for part in role:
        text += "|" + repr(part)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> (64 - SEED_BITS)
