"""WordNet's morphy: the base forms of an English word, as in WordNet 3.0.

It follows lib/morph.c of WordNet 3.0 (morphstr and morphword), as
docs/preprocessing.md §5 says. A word in an exception list gets only its
listed base forms, and none when it is listed with itself first (verb.exc
lists "feed feed fee", so feed never gets fee); any other word gets the
detachment rules in their table order, and the first base form that is a
headword is kept.

It differs from morph.c in three places:

- morph.c's is_defined looks a form up with getindex, which also tries
  spelling variants (hyphens and underscores swapped or removed, periods
  removed); here a form counts only as spelled, as every other matching
  key does. Among the words of the PWN segments, the variants would change
  morphy's result for about 30 forms (40 occurrences), all hyphenated
  (built-in, worn-out); morphy is tried only after the Stanza lemma and
  the surface, and none of them is reached if Stanza splits the words at
  their hyphens, so at most these mentions change.
- morph.c sends a verb of several words with a preposition (look_at) to
  morphprep. The PWN segments hold no "_", so only a Stanza word holding a
  space could reach that path; it is not written, and such a word stops
  the run, which the full run on the definitions never did.
- A form listed on two lines of an exception list gets the base forms of
  both lines; morph.c reads the one line its binary search finds. Of the
  five such forms of WordNet 3.0, two occur in the segments: aurar, only
  in the definition of eyrir itself (a self-reference, which changes no
  edge), and the adjective offer, whose first base form, off, is the same
  either way.
"""

from __future__ import annotations

from collections.abc import Mapping, Set

from defgraph.graph.types import Pos

# The detachment rules of morph.c (sufx and addr): a suffix and its
# replacement, tried in this order. Adverbs have none.
SUFFIX_RULES: dict[Pos, tuple[tuple[str, str], ...]] = {
    "n": (
        ("s", ""),
        ("ses", "s"),
        ("xes", "x"),
        ("zes", "z"),
        ("ches", "ch"),
        ("shes", "sh"),
        ("men", "man"),
        ("ies", "y"),
    ),
    "v": (
        ("s", ""),
        ("ies", "y"),
        ("es", "e"),
        ("es", ""),
        ("ed", "e"),
        ("ed", ""),
        ("ing", "e"),
        ("ing", ""),
    ),
    "a": (("er", ""), ("est", ""), ("er", "e"), ("est", "e")),
    "r": (),
}
# The prepositions of morph.c that mark a verb of several words.
PREPOSITIONS = frozenset(
    {
        "to",
        "at",
        "of",
        "on",
        "off",
        "in",
        "out",
        "up",
        "down",
        "from",
        "with",
        "into",
        "for",
        "about",
        "between",
    }
)
WORD_SEPARATOR = "_"
# WordNet's strtolower cuts a word at "(", where an adjective marker such
# as (a) may follow it.
MARKER_START = "("
PART_SEPARATORS = frozenset({"_", "-"})
FUL_ENDING = "ful"
NOUN_ENDING_KEPT = "ss"
SHORTEST_NOUN_LENGTH = 3


def ends_with(word: str, suffix: str) -> bool:
    """Tell whether a word ends with a suffix shorter than itself (morph.c strend).

    Parameters
    ----------
    word
        A word.
    suffix
        A suffix.

    Returns
    -------
    bool
        True when the word is longer than the suffix and ends with it.
    """
    return len(suffix) < len(word) and word.endswith(suffix)


def detach_suffix(word: str, suffix: str, replacement: str) -> str:
    """Apply one detachment rule (morph.c wordbase).

    Parameters
    ----------
    word
        A word.
    suffix
        The suffix the rule removes.
    replacement
        What the rule puts in its place.

    Returns
    -------
    str
        The word with the suffix replaced, or the word itself when it does
        not end with the suffix.
    """
    if not ends_with(word, suffix):
        return word
    return word[: len(word) - len(suffix)] + replacement


def find_word_base(
    word: str, pos: Pos, lemmas: Set[str], exception_list: Mapping[str, tuple[str, ...]]
) -> str | None:
    """Return the base form of one word (morph.c morphword).

    Parameters
    ----------
    word
        A lowercased word without separators.
    pos
        The part of speech.
    lemmas
        The lemmas of the headwords of that part of speech.
    exception_list
        That part of speech's exception list: listed form -> base forms.

    Returns
    -------
    str | None
        The first listed base form when the word is listed (whether or not
        it is a headword); otherwise the first rule's result that differs
        from the word and is a headword. None when there is neither. A noun
        ending in "ful" is reduced without it, and the ending is put back.
    """
    if word in exception_list:
        return exception_list[word][0]
    stem = word
    ending = ""
    if pos == "n" and ends_with(word, FUL_ENDING):
        stem = word[: len(word) - len(FUL_ENDING)]
        ending = FUL_ENDING
    elif pos == "n" and (
        word.endswith(NOUN_ENDING_KEPT) or len(word) < SHORTEST_NOUN_LENGTH
    ):
        return None
    for suffix, replacement in SUFFIX_RULES[pos]:
        base = detach_suffix(stem, suffix, replacement)
        if base != stem and base in lemmas:
            return base + ending
    return None


def count_separator_runs(text: str) -> int:
    """Count the runs of "_" and "-" in a text (morph.c cntwords, minus one).

    Parameters
    ----------
    text
        A lowercased text without spaces.

    Returns
    -------
    int
        How many runs of consecutive separators it holds.
    """
    run_count = 0
    is_in_run = False
    for character in text:
        if character in PART_SEPARATORS:
            if not is_in_run:
                run_count += 1
            is_in_run = True
        else:
            is_in_run = False
    return run_count


def split_parts(text: str) -> tuple[list[str], list[str]]:
    """Split a text into its parts the way morphstr does.

    morphstr cuts at the next separator once for each run of separators,
    so the rest of a longer run stays at the start of the next part.

    Parameters
    ----------
    text
        A lowercased text without spaces.

    Returns
    -------
    tuple[list[str], list[str]]
        The parts, and the separator after each part but the last.
    """
    parts = []
    separators = []
    start = 0
    for _run in range(count_separator_runs(text)):
        end = start
        while text[end] not in PART_SEPARATORS:
            end += 1
        parts.append(text[start:end])
        separators.append(text[end])
        start = end + 1
    parts.append(text[start:])
    return parts, separators


def has_preposition(text: str) -> bool:
    """Tell whether a word after the first of a "_"-joined text is a preposition.

    Parameters
    ----------
    text
        A lowercased text whose words are joined by "_".

    Returns
    -------
    bool
        True when any word but the first is in PREPOSITIONS.
    """
    words = text.split(WORD_SEPARATOR)
    return any(word in PREPOSITIONS for word in words[1:])


def find_part_bases(
    text: str, pos: Pos, lemmas: Set[str], exception_list: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    """Morph each part of a text and keep the result if it is a headword.

    Parameters
    ----------
    text
        A lowercased text without spaces.
    pos
        The part of speech.
    lemmas
        The lemmas of the headwords of that part of speech.
    exception_list
        That part of speech's exception list.

    Returns
    -------
    tuple[str, ...]
        The text with each part replaced by its base form (or kept), when
        that differs from the text and is a headword; otherwise nothing.
    """
    parts, separators = split_parts(text)
    pieces = []
    for place, part in enumerate(parts):
        base = find_word_base(part, pos, lemmas, exception_list)
        pieces.append(part if base is None else base)
        if place < len(separators):
            pieces.append(separators[place])
    joined = "".join(pieces)
    if joined != text and joined in lemmas:
        return (joined,)
    return ()


def find_morphy_bases(
    word: str, pos: Pos, lemmas: Set[str], exception_list: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    """Return the base forms morphy gives a word, in the order WordNet tries them.

    Parameters
    ----------
    word
        The word as written; it is lowercased, its spaces become "_", and it
        is cut at its first "(".
    pos
        The part of speech.
    lemmas
        The lemmas of the headwords of that part of speech.
    exception_list
        That part of speech's exception list: listed form -> base forms.

    Returns
    -------
    tuple[str, ...]
        Every listed base form, in the list's order, when the word is
        listed with a first base form other than itself (not all of them
        need be headwords); otherwise at most one base form, which is a
        headword, except that for a noun ending in "ful" it is the stem
        without "ful" that is a headword, as in morph.c.

    Raises
    ------
    ValueError
        For a verb of several words with a preposition (see the module's
        docstring).
    """
    text = word.lower().replace(" ", WORD_SEPARATOR).split(MARKER_START)[0]
    listed = exception_list.get(text)
    if listed is not None and listed[0] != text:
        return listed
    if pos != "v":
        base = find_word_base(text, pos, lemmas, exception_list)
        if base is not None and base != text:
            return (base,)
    if pos == "v" and WORD_SEPARATOR in text and has_preposition(text):
        message = f"morphprep is not written, for the verb {text!r}"
        raise ValueError(message)
    return find_part_bases(text, pos, lemmas, exception_list)
