"""Tests for matching.py, spans.py and mentions.py of src/defgraph/build_graph.

Every segment, its tokens (with UD tags and heads as UD English EWT and
UD Japanese GSD would give them) and the headwords are written by hand.
Each expected mention or event is read off the rules of
docs/preprocessing.md §5 and §6, as the comment of each test shows.
"""

import pytest

from defgraph.build_graph.events import (
    FIXED_EXPRESSION_MENTION,
    HEAD_OUTSIDE_SPAN,
    MORPHY_FALLBACK,
    NO_CONTENT_SPAN,
    NO_HEADWORD,
    NO_POS,
    NO_POS_SPAN,
    NORMALIZED_FORM_FALLBACK,
    OTHER_POS_FALLBACK,
    PARTIAL_FIXED_SPAN,
    PRONOUN_NOUN,
    SEVERAL_POS,
    SPAN_AS_WRITTEN_FALLBACK,
    SPAN_CENTER_WITHOUT_POS_FALLBACK,
    SPAN_MENTION,
    SPAN_OTHER_POS_FALLBACK,
    SURFACE_FALLBACK,
    TOKEN_MENTION,
)
from defgraph.build_graph.matching import make_headwords, make_segment_tokens
from defgraph.build_graph.mentions import find_mentions
from defgraph.build_graph.tokens import Token
from defgraph.graph.types import Node, Segment

SYNSET = "00000010-n"
NOUN_TAG = "名詞,普通名詞,一般,*,*,*"
SPACE_TAG = "空白,*,*,*,*,*"


def make_tokens(text, rows):
    """Make tokens from (surface, upos, xpos, head, relation, base form) rows."""
    tokens = []
    start = 0
    for position, (surface, upos, xpos, head, relation, base_form) in enumerate(rows):
        start = text.index(surface, start)
        token = Token(
            synset=SYNSET,
            segment_index=0,
            position=position,
            start=start,
            end=start + len(surface),
            surface=surface,
            base_form=base_form,
            normalized_form=base_form,
            upos=upos,
            xpos=xpos,
            head=head,
            relation=relation,
            is_split=False,
        )
        tokens.append(token)
        start += len(surface)
    return tokens


def english_words(lemmas, exception_lists=None):
    """Make PWN-like headwords from (lemma, pos) pairs."""
    nodes = [Node(lemma, pos) for lemma, pos in lemmas]
    if exception_lists is None:
        exception_lists = {"n": {}, "v": {}, "a": {}, "r": {}}
    return make_headwords("en", nodes, exception_lists)


def japanese_words(lemmas):
    """Make JWN-like headwords from (lemma, pos) pairs."""
    nodes = [Node(lemma, pos) for lemma, pos in lemmas]
    return make_headwords("ja", nodes, {})


def run(text, rows, headwords, *, level="L1"):
    """Match one segment."""
    segment = Segment(SYNSET, 0, text)
    tokens = make_tokens(text, rows)
    mentions, events = find_mentions([segment], tokens, headwords, level)
    found = [(m.surface, m.node.lemma, m.node.pos) for m in mentions]
    return found, events


def names(events, prefix=""):
    found = []
    for event in events:
        if event.name.startswith(prefix):
            found.append(event.name)
    return found


def details(events, name):
    found = []
    for event in events:
        if event.name == name:
            found.append((event.form, event.lemma, event.pos))
    return found


def noun(surface, head=None, relation="root", base_form=None):
    return (surface, "NOUN", "NN", head, relation, base_form or surface.lower())


# Single tokens (§5).


def test_the_lemma_key_comes_first():
    found, events = run(
        "dogs", [noun("dogs", base_form="dog")], english_words({("dog", "n")})
    )
    assert found == [("dogs", "dog", "n")]
    assert names(events, "mentions") == [TOKEN_MENTION]
    assert names(events, "fallback") == []


def test_a_key_is_spelled_as_lemmas_are_without_accents():
    # By hand (docs/graph_format.md §2): "Café" lowercased is "café", and
    # without its accent "cafe", which is the headword.
    found, events = run(
        "Café", [noun("Café", base_form="café")], english_words({("cafe", "n")})
    )
    assert found == [("Café", "cafe", "n")]
    assert names(events, "fallback") == []


def test_a_letter_without_a_decomposition_is_not_respelled():
    # œ has no canonical decomposition, so "œuvre" stays "œuvre" and does
    # not reach the headword oeuvre.
    found, events = run("œuvre", [noun("œuvre")], english_words({("oeuvre", "n")}))
    assert found == []
    assert names(events, "unmatched") == [NO_HEADWORD]


def test_the_surface_key_is_used_after_the_lemma_and_counted():
    # Stanza's lemma "datum" is no headword; the surface "data" is.
    found, events = run(
        "data", [noun("data", base_form="datum")], english_words({("data", "n")})
    )
    assert found == [("data", "data", "n")]
    assert details(events, SURFACE_FALLBACK) == [("data", "data", "n")]


def test_morphy_is_used_after_the_surface_and_counted():
    exception_lists = {"n": {"geese": ("goose",)}, "v": {}, "a": {}, "r": {}}
    found, events = run(
        "geese",
        [noun("geese")],
        english_words({("goose", "n")}, exception_lists=exception_lists),
    )
    assert found == [("geese", "goose", "n")]
    assert details(events, MORPHY_FALLBACK) == [("geese", "goose", "n")]


def test_another_part_of_speech_is_used_when_only_one_has_the_word():
    # breakfast tagged VERB; the dictionary lists breakfast as a noun only.
    rows = [("breakfast", "VERB", "VB", None, "root", "breakfast")]
    found, events = run("breakfast", rows, english_words({("breakfast", "n")}))
    assert found == [("breakfast", "breakfast", "n")]
    assert details(events, OTHER_POS_FALLBACK) == [("breakfast", "breakfast", "n")]


def test_a_word_under_several_other_parts_of_speech_is_dropped():
    # fast tagged NOUN; the dictionary lists fast as a and r only.
    found, events = run(
        "fast", [noun("fast")], english_words({("fast", "a"), ("fast", "r")})
    )
    assert found == []
    assert details(events, SEVERAL_POS) == [("fast", "", "NOUN")]


def test_the_first_written_key_with_another_part_of_speech_decides():
    # The lemma "right" is a noun; the surface "rights" an adjective. The
    # lemma comes first, so n is used.
    rows = [("rights", "VERB", "VBZ", None, "root", "right")]
    found, _events = run(
        "rights", rows, english_words({("right", "n"), ("rights", "a")})
    )
    assert found == [("rights", "right", "n")]


def test_an_interjection_gives_no_part_of_speech():
    rows = [("Oh", "INTJ", "UH", None, "root", "oh")]
    found, events = run("Oh", rows, english_words({("oh", "n")}))
    assert found == []
    assert details(events, NO_POS) == [("oh", "", "INTJ")]


def test_a_content_token_with_no_headword_is_counted():
    found, events = run(
        "dogs", [noun("dogs", base_form="dog")], english_words({("cat", "n")})
    )
    assert found == []
    assert details(events, NO_HEADWORD) == [("dog", "", "NOUN")]


def test_an_unmatched_token_shows_the_key_that_was_looked_up():
    # By hand: the first key of "Crème" is its base form "crème" spelled
    # as lemmas are, "creme"; unmatched.tsv shows that key, not "crème".
    found, events = run(
        "Crème", [noun("Crème", base_form="crème")], english_words({("dog", "n")})
    )
    assert found == []
    assert details(events, NO_HEADWORD) == [("creme", "", "NOUN")]


def test_english_keys_are_lowercased():
    found, _events = run(
        "Dogs", [noun("Dogs", base_form="Dog")], english_words({("dog", "n")})
    )
    assert found == [("Dogs", "dog", "n")]


def test_a_pronoun_tagged_a_common_noun_is_a_noun():
    rows = [("someone", "PRON", "NN", None, "root", "someone")]
    found, events = run("someone", rows, english_words({("someone", "n")}))
    assert found == [("someone", "someone", "n")]
    assert names(events, "pronouns") == [PRONOUN_NOUN]
    rows = [("it", "PRON", "PRP", None, "root", "it")]
    assert run("it", rows, english_words({("it", "n")}))[0] == []


def japanese(surface, base_form, normalized_form, upos="NOUN"):
    return Token(
        synset=SYNSET,
        segment_index=0,
        position=0,
        start=0,
        end=len(surface),
        surface=surface,
        base_form=base_form,
        normalized_form=normalized_form,
        upos=upos,
        xpos=NOUN_TAG,
        head=None,
        relation="root",
        is_split=False,
    )


def run_japanese_token(token, lemmas):
    headwords = japanese_words(lemmas)
    segment = Segment(SYNSET, 0, token.surface)
    mentions, events = find_mentions([segment], [token], headwords, "L0")
    found = [(m.surface, m.node.lemma, m.node.pos) for m in mentions]
    return found, events


def test_the_japanese_normalized_form_is_the_last_key():
    found, events = run_japanese_token(
        japanese("すし", "すし", "寿司"), {("寿司", "n")}
    )
    assert found == [("すし", "寿司", "n")]
    assert details(events, NORMALIZED_FORM_FALLBACK) == [("すし", "寿司", "n")]


def test_the_normalized_form_is_never_tried_with_another_part_of_speech():
    token = japanese("すし", "すし", "寿司", upos="VERB")
    found, events = run_japanese_token(token, {("寿司", "n")})
    assert found == []
    assert names(events, "unmatched") == [NO_HEADWORD]


# Spans (§6).


HOT_DOG_STAND = [
    ("hot", "ADJ", "JJ", 1, "amod", "hot"),
    noun("dog", 2, "compound"),
    noun("stand"),
]


def test_a_span_is_matched_before_its_tokens_at_l1_only():
    lemmas = {("hot_dog", "n"), ("hot", "a"), ("dog", "n"), ("stand", "n")}
    found, events = run("hot dog stand", HOT_DOG_STAND, english_words(lemmas))
    assert found == [("hot dog", "hot_dog", "n"), ("stand", "stand", "n")]
    assert names(events, "mentions") == [SPAN_MENTION, TOKEN_MENTION]
    found, _events = run(
        "hot dog stand", HOT_DOG_STAND, english_words(lemmas), level="L0"
    )
    assert found == [("hot", "hot", "a"), ("dog", "dog", "n"), ("stand", "stand", "n")]


def test_the_longest_span_wins():
    lemmas = {("hot_dog", "n"), ("hot_dog_stand", "n")}
    found, _events = run("hot dog stand", HOT_DOG_STAND, english_words(lemmas))
    assert found == [("hot dog stand", "hot_dog_stand", "n")]


def test_the_last_token_of_a_span_is_read_as_its_base_form():
    rows = [("Hot", "ADJ", "JJ", 1, "amod", "hot"), noun("dogs", base_form="dog")]
    found, events = run("Hot dogs", rows, english_words({("hot_dog", "n")}))
    assert found == [("Hot dogs", "hot_dog", "n")]
    assert names(events, "fallback") == []


def test_a_span_is_spelled_as_lemmas_are_without_accents():
    # By hand: "Café noir" becomes "cafe_noir".
    rows = [noun("Café", 1, "compound", base_form="café"), noun("noir")]
    found, events = run("Café noir", rows, english_words({("cafe_noir", "n")}))
    assert found == [("Café noir", "cafe_noir", "n")]
    assert names(events, "mentions") == [SPAN_MENTION]


def test_a_span_as_written_is_the_second_key():
    # duck-billed: the base form key "duck-bill" is no headword.
    rows = [
        noun("duck", 2, "compound"),
        ("-", "PUNCT", "HYPH", 2, "punct", "-"),
        ("billed", "ADJ", "JJ", None, "root", "bill"),
    ]
    found, events = run("duck-billed", rows, english_words({("duck-billed", "a")}))
    assert found == [("duck-billed", "duck-billed", "a")]
    assert details(events, SPAN_AS_WRITTEN_FALLBACK) == [
        ("duck-billed", "duck-billed", "a")
    ]


def test_a_closed_class_token_attached_outside_blocks_the_span():
    # "used to treat": to is attached to treat, outside "used to".
    rows = [
        ("used", "VERB", "VBD", None, "root", "use"),
        ("to", "PART", "TO", 2, "mark", "to"),
        ("treat", "VERB", "VB", 0, "xcomp", "treat"),
    ]
    lemmas = {("used_to", "v"), ("use", "v"), ("treat", "v")}
    found, events = run("used to treat", rows, english_words(lemmas))
    assert found == [("used", "use", "v"), ("treat", "treat", "v")]
    assert details(events, HEAD_OUTSIDE_SPAN) == [("used to", "", "")]


def test_a_closed_class_token_attached_inside_keeps_the_span():
    # "used to": to attached to used, inside the span.
    rows = [
        ("used", "VERB", "VBD", None, "root", "use"),
        ("to", "PART", "TO", 0, "mark", "to"),
    ]
    found, _events = run("used to", rows, english_words({("used_to", "v")}))
    assert found == [("used to", "used_to", "v")]


BECAUSE_OF_RAIN = [
    ("because", "SCONJ", "IN", 2, "case", "because"),
    ("of", "ADP", "IN", 0, "fixed", "of"),
    noun("rain"),
]


def test_a_span_with_part_of_a_fixed_expression_is_passed_over():
    found, events = run(
        "because of rain", BECAUSE_OF_RAIN, english_words({("of_rain", "n")})
    )
    assert found == []
    assert details(events, PARTIAL_FIXED_SPAN) == [("of rain", "", "")]


def test_a_whole_functional_fixed_expression_is_never_a_mention():
    found, events = run(
        "because of rain", BECAUSE_OF_RAIN, english_words({("because_of", "r")})
    )
    assert found == []
    assert details(events, NO_CONTENT_SPAN) == [("because of", "", "")]


def test_a_whole_adverbial_fixed_expression_is_a_mention():
    # of course: the chain head "of" is advmod, not functional. Its UPOS
    # gives no part of speech, so the headword's only one is used.
    rows = [
        ("of", "ADP", "IN", 2, "advmod", "of"),
        noun("course", 0, "fixed"),
        ("true", "ADJ", "JJ", None, "root", "true"),
    ]
    found, events = run("of course true", rows, english_words({("of_course", "r")}))
    assert found == [("of course", "of_course", "r")]
    assert names(events, "mentions") == [FIXED_EXPRESSION_MENTION]
    assert details(events, SPAN_CENTER_WITHOUT_POS_FALLBACK) == [
        ("of course", "of_course", "r")
    ]


def test_a_span_takes_the_one_other_part_of_speech_of_its_key():
    found, events = run(
        "hot dog stand", HOT_DOG_STAND, english_words({("hot_dog", "v")})
    )
    assert found == [("hot dog", "hot_dog", "v")]
    assert details(events, SPAN_OTHER_POS_FALLBACK) == [("hot dog", "hot_dog", "v")]


def test_a_span_whose_key_has_several_other_parts_of_speech_is_passed_over():
    lemmas = {("hot_dog", "v"), ("hot_dog", "a")}
    found, events = run("hot dog stand", HOT_DOG_STAND, english_words(lemmas))
    assert found == []
    assert details(events, NO_POS_SPAN) == [("hot dog", "", "")]


def test_japanese_spaces_are_neither_checked_nor_the_center_token():
    # イ is the root; the 空白 token after it has no head. The span takes
    # イ's part of speech; were the space checked, its missing head would
    # block the span, and were it a center token, it would give none.
    text = "イ\N{IDEOGRAPHIC SPACE}ア"
    rows = [
        ("イ", "NOUN", NOUN_TAG, None, "root", "イ"),
        ("\N{IDEOGRAPHIC SPACE}", "", SPACE_TAG, None, "", "\N{IDEOGRAPHIC SPACE}"),
        ("ア", "NOUN", NOUN_TAG, 0, "compound", "ア"),
    ]
    lemmas = {(text, "n"), (text, "v")}
    found, events = run(text, rows, japanese_words(lemmas))
    assert found == [(text, text, "n")]
    assert names(events, "fallback") == []


# The whole dictionary.


def test_tokens_of_a_segment_that_does_not_exist_are_refused():
    headwords = english_words({("dog", "n")})
    tokens = make_tokens("dog", [noun("dog")])
    with pytest.raises(ValueError, match="not a segment"):
        find_mentions([], tokens, headwords, "L0")


def test_a_segment_without_tokens_is_refused():
    headwords = english_words({("dog", "n")})
    with pytest.raises(ValueError, match="has no token"):
        find_mentions([Segment(SYNSET, 0, "dog")], [], headwords, "L0")


def test_each_function_token_is_counted_with_its_reason():
    found, events = run(
        "because of rain", BECAUSE_OF_RAIN, english_words({("rain", "n")})
    )
    assert found == [("rain", "rain", "n")]
    assert names(events, "function tokens") == ["function tokens: closed class"] * 2


def test_a_token_of_another_segment_is_refused():
    token = make_tokens("dog", [noun("dog")])[0]
    with pytest.raises(ValueError, match="a token of"):
        make_segment_tokens(Segment("00000020-n", 0, "dog"), [token], "en")


def test_a_span_whose_heads_all_stay_inside_is_refused():
    # Two tokens attached to each other: no dependency tree allows it, and
    # the span has no center token.
    rows = [noun("hot", 1, "compound"), noun("dog", 0, "compound")]
    with pytest.raises(ValueError, match="no head outside"):
        run("hot dog", rows, english_words({("hot_dog", "n")}))


def test_a_token_whose_surface_is_not_the_segment_text_is_refused():
    # The stored analysis says "dog" at 0-3, but the segment reads "cat".
    token = make_tokens("dog", [noun("dog")])[0]
    with pytest.raises(ValueError, match="is not the text at 0-3"):
        make_segment_tokens(Segment(SYNSET, 0, "cat"), [token], "en")


def test_an_affix_attached_outside_the_span_does_not_block_it():
    # 経済的政策: 的 (PART, Sudachi 接尾辞) is attached to 政策, outside 経済的.
    # An affix is no closed-class token, so condition 3 does not check it;
    # it is the center token, whose UPOS gives no part of speech, so the
    # headword's only part of speech is used.
    suffix = "接尾辞,形状詞的,*,*,*,*"
    rows = [
        ("経済", "NOUN", NOUN_TAG, 2, "nmod", "経済"),
        ("的", "PART", suffix, 2, "mark", "的"),
        ("政策", "NOUN", NOUN_TAG, None, "root", "政策"),
    ]
    lemmas = {("経済的", "a"), ("経済", "n"), ("政策", "n")}
    found, events = run("経済的政策", rows, japanese_words(lemmas))
    assert found == [("経済的", "経済的", "a"), ("政策", "政策", "n")]
    assert details(events, SPAN_CENTER_WITHOUT_POS_FALLBACK) == [
        ("経済的", "経済的", "a")
    ]


def test_another_part_of_speech_reached_by_a_later_key_counts_both_fallbacks():
    # Tending tagged NOUN, Stanza lemma "tend"; the dictionary lists only
    # the adjective tending. The lemma reaches nothing under v, a or r; the
    # surface "tending" reaches a. Both the surface key and the other part of
    # speech are counted, as §5 asks.
    rows = [("Tending", "NOUN", "NN", None, "root", "tend")]
    found, events = run("Tending", rows, english_words({("tending", "a")}))
    assert found == [("Tending", "tending", "a")]
    assert details(events, SURFACE_FALLBACK) == [("Tending", "tending", "a")]
    assert details(events, OTHER_POS_FALLBACK) == [("Tending", "tending", "a")]


def test_another_part_of_speech_reached_by_the_lemma_counts_one_fallback():
    rows = [("breakfast", "VERB", "VB", None, "root", "breakfast")]
    _found, events = run("breakfast", rows, english_words({("breakfast", "n")}))
    assert names(events, "fallback") == [OTHER_POS_FALLBACK]
