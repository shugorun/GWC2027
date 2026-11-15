"""Match spans of two or more tokens to headwords (docs/preprocessing.md §6).

A span is tried only when one of its keys spells a headword. It must then
meet three conditions: it holds a content token or is exactly one whole
fixed expression that is not functional; it holds no part of a fixed
expression without the rest; and every closed-class token in it has its
head inside it. Its part of speech comes from its center token. A span
that spells a headword but fails adds an event naming why.
"""

from __future__ import annotations

from defgraph.build_graph.events import (
    FIXED_EXPRESSION_MENTION,
    HEAD_OUTSIDE_SPAN,
    NO_CONTENT_SPAN,
    NO_POS_SPAN,
    PARTIAL_FIXED_SPAN,
    SPAN_AS_WRITTEN_FALLBACK,
    SPAN_CENTER_WITHOUT_POS_FALLBACK,
    SPAN_MENTION,
    SPAN_OTHER_POS_FALLBACK,
    Event,
)
from defgraph.build_graph.matching import (
    Headwords,
    SegmentTokens,
    add_event,
    make_mention,
)
from defgraph.build_graph.tokens import (
    FixedExpression,
    Token,
    get_upos_pos,
    is_closed_class,
    is_space,
)
from defgraph.graph.types import (
    PARTS_OF_SPEECH,
    Language,
    Mention,
    Node,
    Pos,
    make_pwn_style_lemma,
)


def make_span_text(text: str, language: Language) -> str:
    """Write a span's text the way the dictionary writes its lemmas.

    Parameters
    ----------
    text
        Characters of a segment.
    language
        "ja" or "en".

    Returns
    -------
    str
        English: spelled by make_pwn_style_lemma (lowercased, without
        accents, with spaces turned into "_"). Japanese: as it is.
    """
    if language == "en":
        return make_pwn_style_lemma(text)
    return text


def list_span_keys(
    segment_tokens: SegmentTokens, first: int, last: int, language: Language
) -> list[tuple[str | None, str]]:
    """List the keys of the span from token `first` to token `last`.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.
    language
        "ja" or "en".

    Returns
    -------
    list[tuple[str | None, str]]
        Each key with the fallback event it adds when used: the span's text
        with its last token replaced by that token's base form (None), then
        the span's text as written (SPAN_AS_WRITTEN_FALLBACK).
    """
    text = segment_tokens.segment.segment
    first_token = segment_tokens.tokens[first]
    last_token = segment_tokens.tokens[last]
    with_base_form = text[first_token.start : last_token.start] + last_token.base_form
    as_written = text[first_token.start : last_token.end]
    return [
        (None, make_span_text(with_base_form, language)),
        (SPAN_AS_WRITTEN_FALLBACK, make_span_text(as_written, language)),
    ]


def find_key_pos_list(key: str, headwords: Headwords) -> list[Pos]:
    """List the parts of speech under which a key is a headword.

    Parameters
    ----------
    key
        A matching key.
    headwords
        The headwords.

    Returns
    -------
    list[Pos]
        The parts of speech, in the order n, v, a, r.
    """
    pos_list = []
    for pos in PARTS_OF_SPEECH:
        if key in headwords.lemmas_by_pos[pos]:
            pos_list.append(pos)
    return pos_list


def find_whole_expression(
    segment_tokens: SegmentTokens, first: int, last: int
) -> FixedExpression | None:
    """Return the fixed expression that is exactly the span, if there is one.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.

    Returns
    -------
    FixedExpression | None
        The expression whose members are exactly the span's tokens, or None.
    """
    expression = segment_tokens.expression_by_member.get(first)
    if expression is None:
        return None
    if expression.positions != tuple(range(first, last + 1)):
        return None
    return expression


def has_content_token(segment_tokens: SegmentTokens, first: int, last: int) -> bool:
    """Tell whether the span holds a content token (condition 1).

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.

    Returns
    -------
    bool
        True when a token of the span has no function-token reason.
    """
    reasons = segment_tokens.function_reasons[first : last + 1]
    return any(reason is None for reason in reasons)


def holds_partial_expression(
    segment_tokens: SegmentTokens, first: int, last: int
) -> bool:
    """Tell whether the span holds part of a fixed expression only (condition 2).

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.

    Returns
    -------
    bool
        True when a member in the span has a fellow member outside it.
    """
    for position in range(first, last + 1):
        expression = segment_tokens.expression_by_member.get(position)
        if expression is None:
            continue
        if expression.positions[0] < first or expression.positions[-1] > last:
            return True
    return False


def is_head_inside(token: Token, first: int, last: int) -> bool:
    """Tell whether a token's head is in the span.

    Parameters
    ----------
    token
        A token of the span.
    first
        The position of the span's first token.
    last
        The position of its last token.

    Returns
    -------
    bool
        False for the root, which has no head.
    """
    return token.head is not None and first <= token.head <= last


def has_head_outside(
    segment_tokens: SegmentTokens, first: int, last: int, language: Language
) -> bool:
    """Tell whether a closed-class token of the span has its head outside (condition 3).

    空白 tokens have no head and are not checked; when the span is exactly
    one fixed expression, its members are not checked either.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.
    language
        "ja" or "en".

    Returns
    -------
    bool
        True when a checked closed-class token's head is outside the span.
    """
    is_whole_expression = find_whole_expression(segment_tokens, first, last) is not None
    for token in segment_tokens.tokens[first : last + 1]:
        is_member = token.position in segment_tokens.expression_by_member
        if is_space(token, language) or (is_whole_expression and is_member):
            continue
        is_closed = is_closed_class(token, language, is_fixed_member=is_member)
        if is_closed and not is_head_inside(token, first, last):
            return True
    return False


def find_failed_condition(
    segment_tokens: SegmentTokens, first: int, last: int, language: Language
) -> str | None:
    """Return the first condition of §6 that the span fails.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.
    language
        "ja" or "en".

    Returns
    -------
    str | None
        NO_CONTENT_SPAN, PARTIAL_FIXED_SPAN or HEAD_OUTSIDE_SPAN, or None
        when the span meets all three.
    """
    whole_expression = find_whole_expression(segment_tokens, first, last)
    is_whole_open = whole_expression is not None and not whole_expression.is_functional
    if not has_content_token(segment_tokens, first, last) and not is_whole_open:
        return NO_CONTENT_SPAN
    if holds_partial_expression(segment_tokens, first, last):
        return PARTIAL_FIXED_SPAN
    if has_head_outside(segment_tokens, first, last, language):
        return HEAD_OUTSIDE_SPAN
    return None


def find_center_token(
    segment_tokens: SegmentTokens, first: int, last: int, language: Language
) -> Token:
    """Return the span's center token.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.
    language
        "ja" or "en".

    Returns
    -------
    Token
        The last token of the span, other than a 空白 token, whose head is
        outside the span.

    Raises
    ------
    ValueError
        If no such token exists, which a dependency tree never allows.
    """
    center = None
    for token in segment_tokens.tokens[first : last + 1]:
        if not is_space(token, language) and not is_head_inside(token, first, last):
            center = token
    if center is None:
        segment = segment_tokens.segment
        message = f"{segment.synset}: a span with no head outside it"
        raise ValueError(message)
    return center


def decide_span_pos(
    key: str, center: Token, headwords: Headwords
) -> tuple[Pos, str | None] | None:
    """Decide the part of speech of a span for one key.

    Parameters
    ----------
    key
        One of the span's keys.
    center
        The span's center token.
    headwords
        The headwords.

    Returns
    -------
    tuple[Pos, str | None] | None
        The center token's part of speech when the key is a headword under
        it (no fallback event); otherwise the one part of speech under which
        the key is a headword, with SPAN_OTHER_POS_FALLBACK, or with
        SPAN_CENTER_WITHOUT_POS_FALLBACK when the center token's UPOS gives
        none. None when the key is a headword under no part of speech or
        under several.
    """
    center_pos = get_upos_pos(center, headwords.language)
    if center_pos is not None and key in headwords.lemmas_by_pos[center_pos]:
        return center_pos, None
    pos_list = find_key_pos_list(key, headwords)
    if len(pos_list) != 1:
        return None
    if center_pos is None:
        return pos_list[0], SPAN_CENTER_WITHOUT_POS_FALLBACK
    return pos_list[0], SPAN_OTHER_POS_FALLBACK


def get_mention_kind(segment_tokens: SegmentTokens, first: int, last: int) -> str:
    """Return the kind of a span's mention.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token.

    Returns
    -------
    str
        SPAN_MENTION when the span holds a content token, otherwise
        FIXED_EXPRESSION_MENTION.
    """
    if has_content_token(segment_tokens, first, last):
        return SPAN_MENTION
    return FIXED_EXPRESSION_MENTION


def match_span(
    segment_tokens: SegmentTokens,
    first: int,
    last: int,
    headwords: Headwords,
    events: list[Event],
) -> Mention | None:
    """Match the span from token `first` to token `last` to a headword.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position of the span's first token.
    last
        The position of its last token, after `first`.
    headwords
        The headwords.
    events
        Events to add to: when a key spells a headword, the mention's kind
        and its fallbacks, or the reason the span is passed over.

    Returns
    -------
    Mention | None
        The mention, or None when no key spells a headword or the span is
        passed over.
    """
    language = headwords.language
    segment = segment_tokens.segment
    keys = list_span_keys(segment_tokens, first, last, language)
    is_spelled = any(find_key_pos_list(key, headwords) for _name, key in keys)
    if not is_spelled:
        return None
    start = segment_tokens.tokens[first].start
    end = segment_tokens.tokens[last].end
    span_text = segment.segment[start:end]
    failed = find_failed_condition(segment_tokens, first, last, language)
    if failed is not None:
        add_event(segment, failed, events, (span_text, "", ""))
        return None
    center = find_center_token(segment_tokens, first, last, language)
    for key_fallback, key in keys:
        decided = decide_span_pos(key, center, headwords)
        if decided is None:
            continue
        pos, pos_fallback = decided
        for fallback in (key_fallback, pos_fallback):
            if fallback is not None:
                add_event(segment, fallback, events, (span_text, key, pos))
        kind = get_mention_kind(segment_tokens, first, last)
        add_event(segment, kind, events, (span_text, key, pos))
        return make_mention(segment, start, end, Node(key, pos))
    add_event(segment, NO_POS_SPAN, events, (span_text, "", ""))
    return None


def find_longest_span_mention(
    segment_tokens: SegmentTokens, first: int, headwords: Headwords, events: list[Event]
) -> tuple[Mention, int] | None:
    """Find the longest span starting at token `first` that is a mention.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    first
        The position the spans start at.
    headwords
        The headwords.
    events
        Events to add to (see match_span).

    Returns
    -------
    tuple[Mention, int] | None
        The mention and the position of the span's last token, or None
        when no span of two or more tokens starting there is a mention.
    """
    for last in range(len(segment_tokens.tokens) - 1, first, -1):
        mention = match_span(segment_tokens, first, last, headwords, events)
        if mention is not None:
            return mention, last
    return None
