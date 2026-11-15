"""Find the mentions of every segment of a dictionary at L0 or L1.

At L0 every content token is matched alone (docs/preprocessing.md §5). At
L1 the tokens are read from left to right: the longest span of two or
more tokens that is a mention is taken and the reading goes on after it;
where no span starts, the token is matched alone (§6).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from defgraph.build_graph.events import FUNCTION_TOKEN_PREFIX, PRONOUN_NOUN, Event
from defgraph.build_graph.matching import (
    Headwords,
    SegmentTokens,
    add_event,
    make_segment_tokens,
    match_token,
)
from defgraph.build_graph.spans import find_longest_span_mention
from defgraph.build_graph.tokens import Token, is_pronoun_noun
from defgraph.graph.types import (
    Language,
    Mention,
    MultiTokenMatching,
    Segment,
    get_mention_sort_key,
)


def group_tokens_by_segment(
    tokens: Iterable[Token],
) -> dict[tuple[str, int], list[Token]]:
    """Group tokens by segment, each group in the order given.

    Parameters
    ----------
    tokens
        Tokens sorted by synset, segment number and position.

    Returns
    -------
    dict[tuple[str, int], list[Token]]
        (synset, segment number) -> the segment's tokens.
    """
    groups: dict[tuple[str, int], list[Token]] = {}
    for token in tokens:
        groups.setdefault((token.synset, token.segment_index), []).append(token)
    return groups


def record_token_classes(
    segment_tokens: SegmentTokens, language: Language, events: list[Event]
) -> None:
    """Add an event for each function token and each pronoun made a content token.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    language
        "ja" or "en".
    events
        Events to add to: FUNCTION_TOKEN_PREFIX followed by the reason, or
        PRONOUN_NOUN.
    """
    segment = segment_tokens.segment
    for token, reason in zip(
        segment_tokens.tokens, segment_tokens.function_reasons, strict=True
    ):
        if reason is not None:
            add_event(segment, FUNCTION_TOKEN_PREFIX + reason, events, ("", "", ""))
        elif is_pronoun_noun(token, language):
            add_event(segment, PRONOUN_NOUN, events, ("", "", ""))


def find_segment_mentions(
    segment_tokens: SegmentTokens,
    headwords: Headwords,
    multi_token_matching: MultiTokenMatching,
    events: list[Event],
) -> list[Mention]:
    """Find the mentions of one segment.

    Parameters
    ----------
    segment_tokens
        The segment and its tokens.
    headwords
        The headwords and exception lists.
    multi_token_matching
        "L0" (tokens alone) or "L1" (spans first).
    events
        Events to add to (see match_token and spans.match_span).

    Returns
    -------
    list[Mention]
        The mentions, from left to right.
    """
    segment = segment_tokens.segment
    tokens = segment_tokens.tokens
    mentions = []
    position = 0
    while position < len(tokens):
        found = None
        if multi_token_matching == "L1":
            found = find_longest_span_mention(
                segment_tokens, position, headwords, events
            )
        if found is not None:
            mentions.append(found[0])
            position = found[1] + 1
            continue
        if segment_tokens.function_reasons[position] is None:
            mention = match_token(segment, tokens[position], headwords, events)
            if mention is not None:
                mentions.append(mention)
        position += 1
    return mentions


def find_mentions(
    segments: Sequence[Segment],
    tokens: Iterable[Token],
    headwords: Headwords,
    multi_token_matching: MultiTokenMatching,
) -> tuple[tuple[Mention, ...], list[Event]]:
    """Find the mentions of every segment of a dictionary.

    Parameters
    ----------
    segments
        Every segment of the dictionary, sorted by synset and number.
    tokens
        The stored analysis of those segments, sorted by synset, segment
        number and position.
    headwords
        The dictionary's headwords and exception lists.
    multi_token_matching
        "L0" or "L1".

    Returns
    -------
    tuple[tuple[Mention, ...], list[Event]]
        The mentions sorted by synset, segment number and start, and the
        events of the token classes and of the matching.

    Raises
    ------
    ValueError
        If a token belongs to no segment (see also make_segment_tokens).
    """
    tokens_by_segment = group_tokens_by_segment(tokens)
    segment_keys = {(segment.synset, segment.segment_index) for segment in segments}
    for key in sorted(tokens_by_segment):
        if key not in segment_keys:
            message = f"tokens of {key[0]} segment {key[1]}, which is not a segment"
            raise ValueError(message)
    mentions: list[Mention] = []
    events: list[Event] = []
    for segment in segments:
        segment_token_list = tokens_by_segment.get(
            (segment.synset, segment.segment_index), []
        )
        segment_tokens = make_segment_tokens(
            segment, segment_token_list, headwords.language
        )
        record_token_classes(segment_tokens, headwords.language, events)
        mentions.extend(
            find_segment_mentions(
                segment_tokens, headwords, multi_token_matching, events
            )
        )
    mentions.sort(key=get_mention_sort_key)
    return tuple(mentions), events


def find_mentions_in_chunks(
    segments: Sequence[Segment],
    tokens: Iterable[Token],
    headwords: Headwords,
    multi_token_matching: MultiTokenMatching,
    chunk_size: int,
) -> tuple[tuple[Mention, ...], list[Event]]:
    """Find the mentions of every segment, chunk_size segments at a time.

    Each segment is matched on its own, so this gives the same mentions and
    events, in the same order, as find_mentions on every segment at once,
    while only one chunk's tokens are held at a time.

    Parameters
    ----------
    segments
        Every segment of the dictionary, sorted by synset and number.
    tokens
        The stored analysis of those segments, sorted by synset, segment
        number and position; read lazily, such as by iterate_tokens.
    headwords
        The dictionary's headwords and exception lists.
    multi_token_matching
        "L0" or "L1".
    chunk_size
        How many segments are matched together.

    Returns
    -------
    tuple[tuple[Mention, ...], list[Event]]
        As find_mentions returns them.

    Raises
    ------
    ValueError
        If a token comes after the last segment.
    """
    token_iterator = iter(tokens)
    next_token = next(token_iterator, None)
    mentions: list[Mention] = []
    events: list[Event] = []
    for chunk_start in range(0, len(segments), chunk_size):
        chunk = segments[chunk_start : chunk_start + chunk_size]
        last_key = (chunk[-1].synset, chunk[-1].segment_index)
        chunk_tokens = []
        while next_token is not None and _get_segment_key(next_token) <= last_key:
            chunk_tokens.append(next_token)
            next_token = next(token_iterator, None)
        chunk_mentions, chunk_events = find_mentions(
            chunk, chunk_tokens, headwords, multi_token_matching
        )
        mentions.extend(chunk_mentions)
        events.extend(chunk_events)
    if next_token is not None:
        message = f"a token after the last segment: {next_token.synset}"
        raise ValueError(message)
    return tuple(mentions), events


def _get_segment_key(token: Token) -> tuple[str, int]:
    """Return the synset and number of a token's segment, which sort as the files do."""
    return (token.synset, token.segment_index)
