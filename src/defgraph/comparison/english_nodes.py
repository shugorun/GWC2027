"""The comparisons with the English nodes limited to those of both dictionaries.

Nothing here reads or writes a file (docs/comparison.md §7).
wkt/pwn_shared/L1 holds only some of the headwords of pwn/shared/L1, so a
JWN node can have PWN translations that Wiktionary lacks, and PWN has
source nodes that Wiktionary lacks. As a check, both English dictionaries
are given the same English nodes: the nodes of wkt/pwn_shared/L1, every
one of which is a node of pwn/shared/L1. pwn/shared/L1 keeps only the
senses of its English nodes; its graph and grounding shares stay, and
only the translations change:

- from JWN, its translations in PWN are English nodes only, and the index
  is divided by the self comparison of PWN so limited; the comparison
  with Wiktionary does not change;
- from PWN, the source nodes are English nodes only, with all their
  senses; the divisors are the self comparisons of JWN and of Wiktionary.

The two comparisons from each source are compared over their common
source nodes, and each gets the p-value of its own shuffles over those
nodes, as differences.py compares two comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from defgraph.comparison.directions import (
    PWN_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    WIKTIONARY_JWN,
    Direction,
    Language,
    make_direction,
    prepare_analysis,
)
from defgraph.comparison.self_comparison import (
    make_self_direction,
    measure_prepared_analysis,
)
from defgraph.graph.types import Node, Sense

# The name of the directions whose PWN graph keeps only its English nodes.
ENGLISH_NODES = "english_nodes"
# The pairs of directions from one source, each named as
# (comparison, direction): the first minus the second is measured.
ENGLISH_NODE_PAIRS = {
    "jwn": ((ENGLISH_NODES, "jwn_to_pwn"), (WIKTIONARY_JWN, "jwn_to_wkt")),
    "pwn": ((ENGLISH_NODES, "pwn_to_jwn"), (ENGLISH_NODES, "pwn_to_wkt")),
}


@dataclass(frozen=True, slots=True)
class EnglishNodeLanguages:
    """The three graphs of the check, PWN with its English nodes only.

    pwn_senses are all the senses of pwn/shared/L1, which the Wiktionary
    nodes take through PWN headwords.
    """

    pwn: Language
    jwn: Language
    wiktionary: Language
    pwn_senses: tuple[Sense, ...]


def find_english_nodes(wiktionary: Language, pwn: Language) -> frozenset[Node]:
    """Return the English nodes: the nodes of the Wiktionary graph.

    Parameters
    ----------
    wiktionary
        wkt/pwn_shared/L1.
    pwn
        pwn/shared/L1.

    Returns
    -------
    frozenset[Node]
        The nodes of wkt/pwn_shared/L1.

    Raises
    ------
    ValueError
        If a Wiktionary node is not a node of pwn/shared/L1, which the
        Wiktionary preprocessing does not allow.
    """
    pwn_nodes = frozenset(pwn.graph.nodes)
    english_nodes = frozenset(wiktionary.graph.nodes)
    missing_nodes = english_nodes - pwn_nodes
    if missing_nodes:
        message = f"{len(missing_nodes)} Wiktionary nodes are not PWN nodes"
        raise ValueError(message)
    return english_nodes


def keep_english_senses(language: Language, english_nodes: frozenset[Node]) -> Language:
    """Return a language whose senses are those of its English nodes only.

    Parameters
    ----------
    language
        pwn/shared/L1 and its grounding share.
    english_nodes
        The English nodes.

    Returns
    -------
    Language
        The same graph and grounding share, with the senses of the other
        nodes removed, so that they translate to nothing and are
        translations of nothing.
    """
    kept_senses = []
    for sense in language.senses:
        if sense.node in english_nodes:
            kept_senses.append(sense)
    return replace(language, senses=tuple(kept_senses))


def make_english_node_languages(
    pwn: Language, jwn: Language, wiktionary: Language
) -> EnglishNodeLanguages:
    """Give PWN only its English nodes, and keep the other two graphs.

    Parameters
    ----------
    pwn
        pwn/shared/L1.
    jwn
        jwn/all/L1.
    wiktionary
        wkt/pwn_shared/L1.

    Returns
    -------
    EnglishNodeLanguages
        PWN with the senses of its English nodes only, JWN, Wiktionary and
        all the senses of PWN.
    """
    english_nodes = find_english_nodes(wiktionary, pwn)
    return EnglishNodeLanguages(
        pwn=keep_english_senses(pwn, english_nodes),
        jwn=jwn,
        wiktionary=wiktionary,
        pwn_senses=pwn.senses,
    )


def make_english_node_directions(
    languages: EnglishNodeLanguages,
) -> dict[str, Direction]:
    """Return the four directions of the check, by name.

    Parameters
    ----------
    languages
        The three graphs, PWN with its English nodes only.

    Returns
    -------
    dict[str, Direction]
        jwn_to_pwn and pwn_to_jwn through synsets; jwn_to_wkt and
        pwn_to_wkt through the PWN synsets of the same headword, as
        wiktionary_jwn and wiktionary_shared_synsets translate.
    """
    pwn, jwn, wiktionary = languages.pwn, languages.jwn, languages.wiktionary
    senses = languages.pwn_senses
    return {
        "jwn_to_pwn": make_direction("jwn_to_pwn", jwn, pwn, SYNSET_TRANSLATION),
        "jwn_to_wkt": make_direction(
            "jwn_to_wkt", jwn, wiktionary, PWN_HEADWORD_TRANSLATION, senses
        ),
        "pwn_to_jwn": make_direction("pwn_to_jwn", pwn, jwn, SYNSET_TRANSLATION),
        "pwn_to_wkt": make_direction(
            "pwn_to_wkt", pwn, wiktionary, PWN_HEADWORD_TRANSLATION, senses
        ),
    }


def find_english_self_index(pwn: Language, analysis: tuple[str, int]) -> float | None:
    """Return the self comparison of PWN with its English nodes only.

    Parameters
    ----------
    pwn
        pwn/shared/L1 with the senses of its English nodes only.
    analysis
        (analysis kind, number of bands).

    Returns
    -------
    float | None
        The preservation index of PWN against itself through synsets, its
        sources and translations being English nodes; None when it is not
        defined.
    """
    direction = make_self_direction(pwn, SYNSET_TRANSLATION, ())
    prepared = prepare_analysis(direction, analysis[0], analysis[1])
    return measure_prepared_analysis(prepared).preservation_index
