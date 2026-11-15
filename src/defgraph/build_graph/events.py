"""Record what each rule of the preprocessing does, segment by segment.

Every rule that changes, drops or falls back on something adds an event
for the segment it acts on, so that the counts of each graph can be taken
over that graph's own segments (docs/preprocessing.md §7). An event names
the rule; a fallback also names the form it started from and the headword
it reached, and an unmatched token its form and UPOS.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from defgraph.build_graph.tokens import (
    CLOSED_CLASS_REASON,
    FIXED_MEMBER_REASON,
    SUDACHI_AFFIX_REASON,
    SUDACHI_PUNCTUATION_REASON,
)
from defgraph.graph.types import LANGUAGE_BY_DICTIONARY, Dictionary

# Making the segments (segments.py).
ROWS_STRIPPED = "rows stripped"
ENTITIES_RESTORED = "rows with entities restored"
SYNSETS_CUT = "synsets cut at nine segments"
SEGMENTS_LOST = "segments lost to the nine-row limit"
NINE_ROWS_NOT_IN_GLOSS = "nine-segment synsets not found in the gloss"
# The analysis (analysis.py).
EMPTY_SUDACHI_TOKENS = "empty Sudachi tokens left out"
VERB_HINTS = "verb hints"
TOKENS_ATTACHED_TO_HINT = "tokens attached to the verb hint"
MULTI_WORD_TOKEN_SPLITS = "multi-word token words split"
MISSING_LEMMAS = "words without a Stanza lemma (surface used)"
UNSTORABLE_LEMMAS = (
    "words whose Stanza lemma holds a tab, a line break or a double quote"
    " (surface used)"
)
MISSING_LANGUAGE_TAGS = "words without a Stanza language-specific tag"
# The kinds of mention, one event per mention.
TOKEN_MENTION = "mentions of one token"
SPAN_MENTION = "mentions of a span with a content token"
FIXED_EXPRESSION_MENTION = "mentions of a whole fixed expression"
MENTION_NAMES = frozenset({TOKEN_MENTION, SPAN_MENTION, FIXED_EXPRESSION_MENTION})
# Why a token is a function token (see tokens.get_function_reason), and the
# pronouns that step 1 of §4 makes content tokens.
FUNCTION_TOKEN_PREFIX = "function tokens: "
PRONOUN_NOUN = "pronouns made content tokens"
# Why a span whose key spells a headword is not a mention.
NO_CONTENT_SPAN = "spans passed over: no content token"
PARTIAL_FIXED_SPAN = "spans passed over: part of a fixed expression"
HEAD_OUTSIDE_SPAN = "spans passed over: a closed-class token's head outside"
NO_POS_SPAN = "spans passed over: no part of speech"
# The fallbacks, written with their details to fallbacks.tsv.
SURFACE_FALLBACK = "fallback: surface key"
NORMALIZED_FORM_FALLBACK = "fallback: normalized form key"
MORPHY_FALLBACK = "fallback: morphy key"
OTHER_POS_FALLBACK = "fallback: other part of speech"
SPAN_AS_WRITTEN_FALLBACK = "fallback: span key as written"
SPAN_OTHER_POS_FALLBACK = "fallback: span other part of speech"
SPAN_CENTER_WITHOUT_POS_FALLBACK = "fallback: span center without part of speech"
FALLBACK_NAMES = frozenset(
    {
        SURFACE_FALLBACK,
        NORMALIZED_FORM_FALLBACK,
        MORPHY_FALLBACK,
        OTHER_POS_FALLBACK,
        SPAN_AS_WRITTEN_FALLBACK,
        SPAN_OTHER_POS_FALLBACK,
        SPAN_CENTER_WITHOUT_POS_FALLBACK,
    }
)
# The content tokens that end without a mention, written with their
# details to unmatched.tsv.
NO_HEADWORD = "unmatched: no headword"
SEVERAL_POS = "unmatched: several parts of speech"
NO_POS = "unmatched: no part of speech"
UNMATCHED_NAMES = frozenset({NO_HEADWORD, SEVERAL_POS, NO_POS})
# The events a graph of any dictionary can have.
SHARED_NAMES = (
    ROWS_STRIPPED,
    ENTITIES_RESTORED,
    FUNCTION_TOKEN_PREFIX + CLOSED_CLASS_REASON,
    FUNCTION_TOKEN_PREFIX + FIXED_MEMBER_REASON,
    PRONOUN_NOUN,
    TOKEN_MENTION,
    SPAN_MENTION,
    FIXED_EXPRESSION_MENTION,
    NO_CONTENT_SPAN,
    PARTIAL_FIXED_SPAN,
    HEAD_OUTSIDE_SPAN,
    NO_POS_SPAN,
    SURFACE_FALLBACK,
    OTHER_POS_FALLBACK,
    SPAN_AS_WRITTEN_FALLBACK,
    SPAN_OTHER_POS_FALLBACK,
    SPAN_CENTER_WITHOUT_POS_FALLBACK,
    NO_HEADWORD,
    SEVERAL_POS,
    NO_POS,
)
# The events only a graph of Japanese definitions can have.
JAPANESE_NAMES = (
    EMPTY_SUDACHI_TOKENS,
    FUNCTION_TOKEN_PREFIX + SUDACHI_AFFIX_REASON,
    FUNCTION_TOKEN_PREFIX + SUDACHI_PUNCTUATION_REASON,
    NORMALIZED_FORM_FALLBACK,
)
# The events only a graph of English definitions can have.
ENGLISH_NAMES = (
    VERB_HINTS,
    TOKENS_ATTACHED_TO_HINT,
    MULTI_WORD_TOKEN_SPLITS,
    MISSING_LEMMAS,
    MISSING_LANGUAGE_TAGS,
    MORPHY_FALLBACK,
)
# Only Wiktionary's text gives Stanza a lemma that tokens.tsv cannot hold
# (it writes the lemma of a double prime, ″, as a double quote).
WIKTIONARY_NAMES = (UNSTORABLE_LEMMAS,)
# The events of the nine-row synsets of wnjpn.db, which only PWN has.
NINE_ROW_NAMES = (SYNSETS_CUT, SEGMENTS_LOST, NINE_ROWS_NOT_IN_GLOSS)


@dataclass(frozen=True, slots=True)
class Event:
    """One action of one rule on one segment.

    `name` is the counter it adds to. For a mention or a fallback, `form`
    is the token's or span's text, and `lemma` and `pos` the headword
    reached; for an unmatched token, `form` is the first key tried and
    `pos` its UPOS; for a span passed over, `form` is the span's text.
    """

    synset: str
    segment_index: int
    name: str
    form: str = ""
    lemma: str = ""
    pos: str = ""


def count_events(
    events: Iterable[Event], segment_keys: set[tuple[str, int]]
) -> Counter[str]:
    """Count the events of some segments by name.

    Parameters
    ----------
    events
        Events of any segments.
    segment_keys
        The (synset, segment number) pairs of the segments to count.

    Returns
    -------
    Counter[str]
        Event name -> how many events of those segments have it.
    """
    counts: Counter[str] = Counter()
    for event in events:
        if (event.synset, event.segment_index) in segment_keys:
            counts[event.name] += 1
    return counts


def count_event_details(
    events: Iterable[Event], segment_keys: set[tuple[str, int]], names: set[str]
) -> Counter[tuple[str, str, str, str]]:
    """Count the events of some names by their details.

    Parameters
    ----------
    events
        Events of any segments.
    segment_keys
        The (synset, segment number) pairs of the segments to count.
    names
        The event names to count.

    Returns
    -------
    Counter[tuple[str, str, str, str]]
        (name, form, lemma, pos) -> how many events of those segments have
        them.
    """
    counts: Counter[tuple[str, str, str, str]] = Counter()
    for event in events:
        if event.name in names and (event.synset, event.segment_index) in segment_keys:
            counts[(event.name, event.form, event.lemma, event.pos)] += 1
    return counts


def list_event_names(dictionary: Dictionary) -> tuple[str, ...]:
    """List every event name a graph of a dictionary can have.

    Parameters
    ----------
    dictionary
        "jwn", "pwn" or "wkt".

    Returns
    -------
    tuple[str, ...]
        The names, sorted.
    """
    names = list(SHARED_NAMES)
    if LANGUAGE_BY_DICTIONARY[dictionary] == "ja":
        names.extend(JAPANESE_NAMES)
    else:
        names.extend(ENGLISH_NAMES)
    if dictionary == "pwn":
        names.extend(NINE_ROW_NAMES)
    if dictionary == "wkt":
        names.extend(WIKTIONARY_NAMES)
    return tuple(sorted(names))
