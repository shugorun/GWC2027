"""The stored analysis of one token, and the rules that read it.

They are described in docs/preprocessing.md §3, §4 and §6.

A token keeps what the analyzers gave it: its place in the segment, its
surface, base form and (Japanese) normalized form, its UPOS and
language-specific tag (PTB for English, Sudachi's six-level part of
speech for Japanese), and its head and relation in UD's dependencies.
The rules tell content tokens from function tokens, find the fixed
expressions of a segment, and give a token's part of speech.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from defgraph.graph.types import Language, Pos

# UD's open classes (https://universaldependencies.org/u/pos/).
OPEN_CLASSES = frozenset({"ADJ", "ADV", "INTJ", "NOUN", "PROPN", "VERB"})
# Sudachi's first-level classes that are never content tokens: prefixes,
# suffixes, punctuation and spaces.
SUDACHI_AFFIX_CLASSES = frozenset({"接頭辞", "接尾辞"})
SUDACHI_PUNCTUATION_CLASS = "補助記号"
SUDACHI_SPACE_CLASS = "空白"
# A pronoun is a noun when its language-specific tag says so.
ENGLISH_NOUN_TAGS = frozenset({"NN", "NNS"})
JAPANESE_COMMON_NOUN_TAG = ("名詞", "普通名詞")
FIXED_RELATION = "fixed"
# The functional relations of the CoNLL 2018 shared task's evaluation.
FUNCTIONAL_RELATIONS = frozenset({"aux", "cop", "mark", "det", "clf", "case", "cc"})
SUDACHI_TAG_SEPARATOR = ","
# tokens.tsv is written without quoting, so no value may hold these.
TSV_FORBIDDEN_CHARACTER = re.compile(r'[\t\r\n"]')
# The part of speech each open class gives; INTJ gives none.
UPOS_PARTS_OF_SPEECH: dict[str, Pos] = {
    "NOUN": "n",
    "PROPN": "n",
    "VERB": "v",
    "ADJ": "a",
    "ADV": "r",
}
PRONOUN_UPOS = "PRON"
# Why a token is a function token: the first applies to tokens that are not
# an open class, the others to open-class tokens (step 2 of §4).
CLOSED_CLASS_REASON = "closed class"
FIXED_MEMBER_REASON = "member of a fixed expression"
SUDACHI_AFFIX_REASON = "Sudachi affix"
SUDACHI_PUNCTUATION_REASON = "Sudachi punctuation or space"


@dataclass(frozen=True, slots=True)
class Token:
    """One token of a segment, as the analyzers gave it.

    `position` counts the segment's stored tokens from 0; `head` is the
    position of the token's head, or None for the root and for Sudachi's
    空白 tokens, which Stanza never sees (their UPOS and relation are
    empty). `is_split` marks a word whose offsets were found by splitting
    its multi-word token's text.
    """

    synset: str
    segment_index: int
    position: int
    start: int
    end: int
    surface: str
    base_form: str
    normalized_form: str
    upos: str
    xpos: str
    head: int | None
    relation: str
    is_split: bool

    def __post_init__(self) -> None:
        """Refuse a value that tokens.tsv cannot hold, as soon as it is made.

        Raises
        ------
        ValueError
            If a text value holds a tab, a line break or a double quote.
        """
        values = (
            self.surface,
            self.base_form,
            self.normalized_form,
            self.upos,
            self.xpos,
            self.relation,
        )
        for value in values:
            if TSV_FORBIDDEN_CHARACTER.search(value) is not None:
                message = (
                    f"{self.synset} {self.segment_index}: token value {value!r}"
                    " holds a tab, a line break or a double quote"
                )
                raise ValueError(message)

    def get_sudachi_classes(self) -> tuple[str, ...]:
        """Return the levels of a Japanese token's Sudachi part of speech.

        Returns
        -------
        tuple[str, ...]
            The levels, from the first (such as 名詞) on.
        """
        return tuple(self.xpos.split(SUDACHI_TAG_SEPARATOR))

    def get_base_relation(self) -> str:
        """Return the token's relation without a subtype (nmod:poss -> nmod).

        Returns
        -------
        str
            The relation before any ":".
        """
        return self.relation.split(":")[0]


@dataclass(frozen=True, slots=True)
class FixedExpression:
    """Tokens of one segment joined by fixed, followed transitively.

    `positions` are the members' positions in the segment, sorted;
    `chain_head` is the position of the one member not attached by fixed.
    The expression is functional when the chain head's relation, without
    its subtype, is one of FUNCTIONAL_RELATIONS.
    """

    positions: tuple[int, ...]
    chain_head: int
    is_functional: bool


def check_positions(tokens: Sequence[Token]) -> None:
    """Check that a segment's tokens are numbered 0, 1, 2, ... in order.

    Parameters
    ----------
    tokens
        The tokens of one segment.

    Raises
    ------
    ValueError
        If a token's position is not its place in the sequence.
    """
    for place, token in enumerate(tokens):
        if token.position != place:
            message = (
                f"{token.synset} segment {token.segment_index}: token at place"
                f" {place} has position {token.position}"
            )
            raise ValueError(message)


def find_chain_head(tokens: Sequence[Token], position: int) -> int:
    """Follow the fixed relations up from a token to the member that has another.

    Parameters
    ----------
    tokens
        The tokens of one segment, numbered as by check_positions.
    position
        The position of a token attached by fixed.

    Returns
    -------
    int
        The position of the first token on the way up whose relation is not
        fixed.

    Raises
    ------
    ValueError
        If a token attached by fixed has no head, or the way up never ends.
    """
    current = position
    for _step in range(len(tokens)):
        token = tokens[current]
        if token.get_base_relation() != FIXED_RELATION:
            return current
        if token.head is None:
            message = f"{token.synset}: a token attached by fixed has no head"
            raise ValueError(message)
        current = token.head
    message = f"{tokens[position].synset}: the fixed relations form a cycle"
    raise ValueError(message)


def get_first_position(expression: FixedExpression) -> int:
    """Return the position of an expression's first member.

    Parameters
    ----------
    expression
        A fixed expression.

    Returns
    -------
    int
        The smallest position among its members.
    """
    return expression.positions[0]


def find_fixed_expressions(tokens: Sequence[Token]) -> tuple[FixedExpression, ...]:
    """Find the fixed expressions of one segment.

    Parameters
    ----------
    tokens
        The tokens of one segment, numbered as by check_positions.

    Returns
    -------
    tuple[FixedExpression, ...]
        The expressions, sorted by their first position.
    """
    members_by_chain_head: dict[int, list[int]] = {}
    for token in tokens:
        if token.get_base_relation() == FIXED_RELATION:
            chain_head = find_chain_head(tokens, token.position)
            members = members_by_chain_head.setdefault(chain_head, [chain_head])
            members.append(token.position)
    expressions = []
    for chain_head, members in members_by_chain_head.items():
        relation = tokens[chain_head].get_base_relation()
        expression = FixedExpression(
            positions=tuple(sorted(members)),
            chain_head=chain_head,
            is_functional=relation in FUNCTIONAL_RELATIONS,
        )
        expressions.append(expression)
    expressions.sort(key=get_first_position)
    return tuple(expressions)


def map_fixed_members(
    expressions: Sequence[FixedExpression],
) -> dict[int, FixedExpression]:
    """Map each member of the fixed expressions to its expression.

    Parameters
    ----------
    expressions
        The fixed expressions of one segment.

    Returns
    -------
    dict[int, FixedExpression]
        Position of a member -> the expression it belongs to.
    """
    expression_by_member: dict[int, FixedExpression] = {}
    for expression in expressions:
        for position in expression.positions:
            expression_by_member[position] = expression
    return expression_by_member


def is_space(token: Token, language: Language) -> bool:
    """Tell whether a token is one of Sudachi's 空白 tokens.

    Parameters
    ----------
    token
        A token.
    language
        "ja" or "en": only Japanese tokens can be spaces.

    Returns
    -------
    bool
        True for a Japanese token whose first Sudachi level is 空白.
    """
    if language != "ja":
        return False
    return token.get_sudachi_classes()[0] == SUDACHI_SPACE_CLASS


def is_pronoun_noun(token: Token, language: Language) -> bool:
    """Tell whether a pronoun is tagged a common noun by its language's tags.

    Parameters
    ----------
    token
        A token.
    language
        "ja" or "en", which says how to read the language-specific tag.

    Returns
    -------
    bool
        True for a PRON with PTB NN or NNS (English) or Sudachi 名詞-普通名詞
        (Japanese), such as someone.
    """
    if token.upos != PRONOUN_UPOS:
        return False
    if language == "en":
        return token.xpos in ENGLISH_NOUN_TAGS
    return token.get_sudachi_classes()[:2] == JAPANESE_COMMON_NOUN_TAG


def is_open_class(token: Token, language: Language) -> bool:
    """Tell whether step 1 of §4 makes a token a content token.

    Parameters
    ----------
    token
        A token.
    language
        "ja" or "en".

    Returns
    -------
    bool
        True when the UPOS is an open class or the token is a pronoun noun.
    """
    return token.upos in OPEN_CLASSES or is_pronoun_noun(token, language)


def get_function_reason(
    token: Token, language: Language, *, is_fixed_member: bool
) -> str | None:
    """Return why a token is a function token, or None for a content token.

    Parameters
    ----------
    token
        A token.
    language
        "ja" or "en": the Sudachi rules apply to Japanese tokens only.
    is_fixed_member
        Whether the token is a member of a fixed expression.

    Returns
    -------
    str | None
        SUDACHI_PUNCTUATION_REASON for a 空白 token, which has no UPOS;
        CLOSED_CLASS_REASON for another token that step 1 does not make a
        content token; for one it does, the first step-2 rule that applies
        (FIXED_MEMBER_REASON, SUDACHI_AFFIX_REASON or
        SUDACHI_PUNCTUATION_REASON); None when no rule applies.
    """
    if is_space(token, language):
        return SUDACHI_PUNCTUATION_REASON
    if not is_open_class(token, language):
        return CLOSED_CLASS_REASON
    if is_fixed_member:
        return FIXED_MEMBER_REASON
    if language == "en":
        return None
    return get_sudachi_reason(token)


def get_sudachi_reason(token: Token) -> str | None:
    """Return the step-2 rule of §4 that Sudachi's tag of a Japanese token applies.

    Parameters
    ----------
    token
        A Japanese token.

    Returns
    -------
    str | None
        SUDACHI_AFFIX_REASON for 接頭辞 and 接尾辞, SUDACHI_PUNCTUATION_REASON
        for 補助記号 and 空白, None for any other class.
    """
    first_class = token.get_sudachi_classes()[0]
    if first_class in SUDACHI_AFFIX_CLASSES:
        return SUDACHI_AFFIX_REASON
    if first_class in {SUDACHI_PUNCTUATION_CLASS, SUDACHI_SPACE_CLASS}:
        return SUDACHI_PUNCTUATION_REASON
    return None


def is_closed_class(token: Token, language: Language, *, is_fixed_member: bool) -> bool:
    """Tell whether a token is a closed-class token, whose head must be in a span.

    Parameters
    ----------
    token
        A token that is not a 空白 token (those are never checked).
    language
        "ja" or "en".
    is_fixed_member
        Whether the token is a member of a fixed expression.

    Returns
    -------
    bool
        False for a token Sudachi tags 接頭辞 or 接尾辞, whatever its UPOS:
        an affix is part of a word. Otherwise True when step 1 of §4 does
        not make it a content token, when it is a member of a fixed
        expression, or when Sudachi tags it 補助記号.
    """
    is_japanese = language == "ja"
    first_class = token.get_sudachi_classes()[0]
    if is_japanese and first_class in SUDACHI_AFFIX_CLASSES:
        return False
    if not is_open_class(token, language) or is_fixed_member:
        return True
    return is_japanese and first_class == SUDACHI_PUNCTUATION_CLASS


def get_upos_pos(token: Token, language: Language) -> Pos | None:
    """Return the part of speech a token's UPOS gives.

    Parameters
    ----------
    token
        A token.
    language
        "ja" or "en".

    Returns
    -------
    Pos | None
        n for NOUN, PROPN and a pronoun noun, v for VERB, a for ADJ, r for
        ADV; None for every other UPOS, INTJ included.
    """
    if is_pronoun_noun(token, language):
        return "n"
    return UPOS_PARTS_OF_SPEECH.get(token.upos)
