"""Match one token to a headword (docs/preprocessing.md §5).

A content token's part of speech comes from its UPOS. Its matching keys
are tried in order with that part of speech; when none is a headword, the
keys taken from the written word are tried with the other parts of speech.
Every key after the first, every other part of speech and every content
token left without a mention adds an event.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from defgraph.build_graph.events import (
    MORPHY_FALLBACK,
    NO_HEADWORD,
    NO_POS,
    NORMALIZED_FORM_FALLBACK,
    OTHER_POS_FALLBACK,
    SEVERAL_POS,
    SURFACE_FALLBACK,
    TOKEN_MENTION,
    Event,
)
from defgraph.build_graph.morphy import find_morphy_bases
from defgraph.build_graph.tokens import (
    FixedExpression,
    Token,
    check_positions,
    find_fixed_expressions,
    get_function_reason,
    get_upos_pos,
    map_fixed_members,
)
from defgraph.graph.types import (
    PARTS_OF_SPEECH,
    Language,
    Mention,
    Node,
    Pos,
    Segment,
    make_pwn_style_lemma,
)


@dataclass(frozen=True, slots=True)
class Headwords:
    """What a matching key is looked up in.

    `lemmas_by_pos` maps each part of speech to the lemmas of every
    headword of the dictionary under it. `exception_lists` maps each part
    of speech to PWN's exception list (listed form -> base forms); it is
    empty for JWN.
    """

    language: Language
    lemmas_by_pos: Mapping[Pos, frozenset[str]]
    exception_lists: Mapping[Pos, Mapping[str, tuple[str, ...]]]


def make_headwords(
    language: Language,
    nodes: Sequence[Node],
    exception_lists: Mapping[Pos, Mapping[str, tuple[str, ...]]],
) -> Headwords:
    """Collect the lemmas of a dictionary's headwords by part of speech.

    Parameters
    ----------
    language
        "ja" or "en".
    nodes
        Every headword of the dictionary (the nodes of its `all` graphs).
    exception_lists
        PWN's exception lists by part of speech; empty for JWN.

    Returns
    -------
    Headwords
        The lemmas of each part of speech, and the exception lists.
    """
    lemma_lists: dict[Pos, list[str]] = {pos: [] for pos in PARTS_OF_SPEECH}
    for node in nodes:
        lemma_lists[node.pos].append(node.lemma)
    lemmas_by_pos: dict[Pos, frozenset[str]] = {}
    for pos, lemmas in lemma_lists.items():
        lemmas_by_pos[pos] = frozenset(lemmas)
    return Headwords(language, lemmas_by_pos, exception_lists)


@dataclass(frozen=True, slots=True)
class SegmentTokens:
    """One segment with its tokens and what the rules of §4 say of each.

    `tokens` are numbered 0, 1, 2, ... by position. `expression_by_member`
    maps the position of each member of a fixed expression to its
    expression. `function_reasons` holds, for each position, why the token
    is a function token, or None for a content token.
    """

    segment: Segment
    tokens: tuple[Token, ...]
    expression_by_member: Mapping[int, FixedExpression]
    function_reasons: tuple[str | None, ...]


def make_segment_tokens(
    segment: Segment, tokens: Sequence[Token], language: Language
) -> SegmentTokens:
    """Apply the rules of §4 to the tokens of one segment.

    Parameters
    ----------
    segment
        The segment.
    tokens
        Its tokens, in order of position.
    language
        "ja" or "en".

    Returns
    -------
    SegmentTokens
        The segment, its tokens, its fixed expressions and the reason each
        token is a function token.

    Raises
    ------
    ValueError
        If the segment has no token, a token belongs to another segment, or
        a token's surface is not the segment's text at its offsets (the
        stored analysis was made from other segments).
    """
    if not tokens:
        message = f"{segment.synset} segment {segment.segment_index} has no token"
        raise ValueError(message)
    for token in tokens:
        if (token.synset, token.segment_index) != (
            segment.synset,
            segment.segment_index,
        ):
            message = f"a token of {token.synset} in {segment.synset}"
            raise ValueError(message)
        if segment.segment[token.start : token.end] != token.surface:
            message = (
                f"{segment.synset} segment {segment.segment_index}: token"
                f" {token.surface!r} is not the text at {token.start}-{token.end}"
            )
            raise ValueError(message)
    check_positions(tokens)
    expression_by_member = map_fixed_members(find_fixed_expressions(tokens))
    reasons = []
    for token in tokens:
        is_member = token.position in expression_by_member
        reason = get_function_reason(token, language, is_fixed_member=is_member)
        reasons.append(reason)
    return SegmentTokens(segment, tuple(tokens), expression_by_member, tuple(reasons))


def make_mention(segment: Segment, start: int, end: int, node: Node) -> Mention:
    """Make the mention of the characters start to end of a segment.

    Parameters
    ----------
    segment
        The segment.
    start
        The first character.
    end
        The character after the last one.
    node
        The headword the characters stand for.

    Returns
    -------
    Mention
        The mention, with the segment's characters as its surface.
    """
    surface = segment.segment[start:end]
    return Mention(segment.synset, segment.segment_index, start, end, surface, node)


def add_event(
    segment: Segment, name: str, events: list[Event], details: tuple[str, str, str]
) -> None:
    """Add an event to a segment.

    Parameters
    ----------
    segment
        The segment the rule acted on.
    name
        The event's name.
    events
        The events to add to.
    details
        The event's form, lemma and part of speech (see Event).
    """
    form, lemma, pos = details
    events.append(Event(segment.synset, segment.segment_index, name, form, lemma, pos))


def list_written_keys(
    token: Token, pos: Pos, headwords: Headwords
) -> list[tuple[str | None, tuple[str, ...]]]:
    """List the keys taken from the written word, in the order of §5.

    Parameters
    ----------
    token
        A content token.
    pos
        The part of speech the keys are for (morphy depends on it).
    headwords
        The headwords and exception lists.

    Returns
    -------
    list[tuple[str | None, tuple[str, ...]]]
        Groups of keys, each with the fallback event it adds when one of
        its keys is used (None for the first group). English: the Stanza
        lemma, the surface (both spelled as lemmas are, by
        make_pwn_style_lemma) and morphy's base forms of the surface.
        Japanese: `dictionary_form` and the surface.
    """
    if headwords.language == "ja":
        return [(None, (token.base_form,)), (SURFACE_FALLBACK, (token.surface,))]
    # Lemmas are lowercase and without accents (docs/graph_format.md §2),
    # so the keys are written the same way.
    surface = make_pwn_style_lemma(token.surface)
    morphy_bases = find_morphy_bases(
        surface,
        pos,
        headwords.lemmas_by_pos[pos],
        headwords.exception_lists[pos],
    )
    return [
        (None, (make_pwn_style_lemma(token.base_form),)),
        (SURFACE_FALLBACK, (surface,)),
        (MORPHY_FALLBACK, morphy_bases),
    ]


def list_token_keys(
    token: Token, pos: Pos, headwords: Headwords
) -> list[tuple[str | None, tuple[str, ...]]]:
    """List every key of a token for its own part of speech, in the order of §5.

    Parameters
    ----------
    token
        A content token.
    pos
        The part of speech its UPOS gives.
    headwords
        The headwords and exception lists.

    Returns
    -------
    list[tuple[str | None, tuple[str, ...]]]
        The written keys (see list_written_keys), then, in Japanese,
        normalized_form.
    """
    keys = list_written_keys(token, pos, headwords)
    if headwords.language == "ja":
        keys.append((NORMALIZED_FORM_FALLBACK, (token.normalized_form,)))
    return keys


def find_first_lemma(keys: Sequence[str], lemmas: frozenset[str]) -> str | None:
    """Return the first key that is a lemma.

    Parameters
    ----------
    keys
        Keys in the order they are tried.
    lemmas
        The lemmas of one part of speech.

    Returns
    -------
    str | None
        The first key among the lemmas, or None.
    """
    for key in keys:
        if key in lemmas:
            return key
    return None


def find_own_pos_lemma(
    token: Token, pos: Pos, headwords: Headwords
) -> tuple[str, str | None] | None:
    """Find the first key of a token that is a headword under its own part of speech.

    Parameters
    ----------
    token
        A content token.
    pos
        The part of speech its UPOS gives.
    headwords
        The headwords and exception lists.

    Returns
    -------
    tuple[str, str | None] | None
        The lemma, and the fallback event its key adds (None for the first
        key); None when no key is a headword.
    """
    lemmas = headwords.lemmas_by_pos[pos]
    for fallback_name, keys in list_token_keys(token, pos, headwords):
        lemma = find_first_lemma(keys, lemmas)
        if lemma is not None:
            return lemma, fallback_name
    return None


def find_other_pos_lemmas(
    token: Token, pos: Pos, headwords: Headwords
) -> tuple[list[tuple[Pos, str]], str | None]:
    """Find the first written key that is a headword under another part of speech.

    Parameters
    ----------
    token
        A content token.
    pos
        The part of speech its UPOS gives, which is left out.
    headwords
        The headwords and exception lists.

    Returns
    -------
    tuple[list[tuple[Pos, str]], str | None]
        For the first group of written keys that reaches a headword under
        any other part of speech: each such part of speech, in the order
        n, v, a, r, with the lemma reached, and the fallback event of that
        group (None for the first group). Morphy's base forms are one group:
        under each part of speech, those morphy gives for it. An empty list
        when no group reaches a headword.
    """
    key_groups_by_pos = []
    for other_pos in PARTS_OF_SPEECH:
        if other_pos != pos:
            key_groups = list_written_keys(token, other_pos, headwords)
            key_groups_by_pos.append((other_pos, key_groups))
    group_count = len(key_groups_by_pos[0][1])
    for group_index in range(group_count):
        found = []
        for other_pos, key_groups in key_groups_by_pos:
            keys = key_groups[group_index][1]
            lemma = find_first_lemma(keys, headwords.lemmas_by_pos[other_pos])
            if lemma is not None:
                found.append((other_pos, lemma))
        if found:
            return found, key_groups_by_pos[0][1][group_index][0]
    return [], None


def get_first_key(token: Token, language: Language) -> str:
    """Return the first key of a token: its base form (spelled as lemmas in English).

    Parameters
    ----------
    token
        A token.
    language
        "ja" or "en".

    Returns
    -------
    str
        The key that unmatched.tsv shows for the token.
    """
    if language == "en":
        return make_pwn_style_lemma(token.base_form)
    return token.base_form


def match_token(
    segment: Segment, token: Token, headwords: Headwords, events: list[Event]
) -> Mention | None:
    """Match one content token to a headword.

    Parameters
    ----------
    segment
        The token's segment.
    token
        A content token.
    headwords
        The headwords and exception lists.
    events
        Events to add to: TOKEN_MENTION for a mention, a fallback event for
        a key after the first and one for another part of speech (both when
        another part of speech is reached by a key after the first), and an
        unmatched event (NO_POS, SEVERAL_POS, NO_HEADWORD) for no mention.

    Returns
    -------
    Mention | None
        The mention, or None when the token stands for no headword.
    """
    unmatched_details = (get_first_key(token, headwords.language), "", token.upos)
    pos = get_upos_pos(token, headwords.language)
    if pos is None:
        add_event(segment, NO_POS, events, unmatched_details)
        return None
    own = find_own_pos_lemma(token, pos, headwords)
    if own is not None:
        lemma, fallback_name = own
        if fallback_name is not None:
            add_event(segment, fallback_name, events, (token.surface, lemma, pos))
        add_event(segment, TOKEN_MENTION, events, (token.surface, lemma, pos))
        return make_mention(segment, token.start, token.end, Node(lemma, pos))
    others, key_fallback = find_other_pos_lemmas(token, pos, headwords)
    if len(others) > 1:
        add_event(segment, SEVERAL_POS, events, unmatched_details)
        return None
    if not others:
        add_event(segment, NO_HEADWORD, events, unmatched_details)
        return None
    other_pos, lemma = others[0]
    if key_fallback is not None:
        add_event(segment, key_fallback, events, (token.surface, lemma, other_pos))
    add_event(segment, OTHER_POS_FALLBACK, events, (token.surface, lemma, other_pos))
    add_event(segment, TOKEN_MENTION, events, (token.surface, lemma, other_pos))
    return make_mention(segment, token.start, token.end, Node(lemma, other_pos))
