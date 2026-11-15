"""Tests for the rules of src/defgraph/build_graph/tokens.py.

The tokens are written by hand with the tags and relations that UD and
Sudachi give the words (UD English EWT: "because of" and "of course" are
joined by fixed; UD Japanese GSD: に対して is a chain of fixed). Each
expected value is read off the rule in docs/preprocessing.md §4 and §6.
"""

import pytest

from defgraph.build_graph.tokens import (
    CLOSED_CLASS_REASON,
    FIXED_MEMBER_REASON,
    SUDACHI_AFFIX_REASON,
    SUDACHI_PUNCTUATION_REASON,
    FixedExpression,
    Token,
    check_positions,
    find_fixed_expressions,
    get_function_reason,
    get_upos_pos,
    is_closed_class,
    is_space,
    map_fixed_members,
)

NOUN_TAG = "名詞,普通名詞,一般,*,*,*"
SUFFIX_TAG = "接尾辞,名詞的,一般,*,*,*"
PUNCTUATION_TAG = "補助記号,読点,*,*,*,*"
SPACE_TAG = "空白,*,*,*,*,*"
PRONOUN_TAG = "代名詞,*,*,*,*,*"


def token(position, upos="NOUN", xpos="NN", head=None, relation="root"):
    return Token(
        synset="00000010-n",
        segment_index=0,
        position=position,
        start=position,
        end=position + 1,
        surface="x",
        base_form="x",
        normalized_form="",
        upos=upos,
        xpos=xpos,
        head=head,
        relation=relation,
        is_split=False,
    )


def test_because_of_is_one_functional_expression():
    # "because of the rain": because -case-> rain, of -fixed-> because.
    tokens = [
        token(0, "SCONJ", "IN", 3, "case"),
        token(1, "ADP", "IN", 0, "fixed"),
        token(2, "DET", "DT", 3, "det"),
        token(3, "NOUN", "NN", None, "root"),
    ]
    assert find_fixed_expressions(tokens) == (
        FixedExpression((0, 1), 0, is_functional=True),
    )


def test_of_course_is_one_expression_that_is_not_functional():
    # "of course true": of -advmod-> true, course -fixed-> of.
    tokens = [
        token(0, "ADP", "IN", 2, "advmod"),
        token(1, "NOUN", "NN", 0, "fixed"),
        token(2, "ADJ", "JJ", None, "root"),
    ]
    assert find_fixed_expressions(tokens) == (
        FixedExpression((0, 1), 0, is_functional=False),
    )


def test_a_chain_of_fixed_relations_is_one_expression():
    # 罪に対して: に -case-> 罪, 対し -fixed-> に, て -fixed-> 対し.
    tokens = [
        token(0, "NOUN", NOUN_TAG, None, "root"),
        token(1, "ADP", "助詞,格助詞,*,*,*,*", 0, "case"),
        token(2, "VERB", "動詞,一般,*,*,*,*", 1, "fixed"),
        token(3, "SCONJ", "助詞,接続助詞,*,*,*,*", 2, "fixed"),
    ]
    assert find_fixed_expressions(tokens) == (
        FixedExpression((1, 2, 3), 1, is_functional=True),
    )


def test_two_expressions_are_kept_apart_and_sorted():
    # "such as" and "because of" before one noun: two chain heads, each with
    # one fixed member.
    tokens = [
        token(0, "ADJ", "JJ", 4, "case"),
        token(1, "ADP", "IN", 0, "fixed"),
        token(2, "SCONJ", "IN", 4, "mark"),
        token(3, "ADP", "IN", 2, "fixed"),
        token(4, "NOUN", "NN", None, "root"),
    ]
    assert find_fixed_expressions(tokens) == (
        FixedExpression((0, 1), 0, is_functional=True),
        FixedExpression((2, 3), 2, is_functional=True),
    )


def test_a_relation_with_a_subtype_is_read_without_it():
    # The chain head is nmod:poss, which is nmod: not functional.
    tokens = [
        token(0, "ADP", "IN", 2, "nmod:poss"),
        token(1, "NOUN", "NN", 0, "fixed"),
        token(2, "NOUN", "NN", None, "root"),
    ]
    assert find_fixed_expressions(tokens)[0].is_functional is False


def test_a_segment_without_fixed_relations_has_no_expression():
    tokens = [token(0, head=None), token(1, "ADP", "IN", 0, "case")]
    assert find_fixed_expressions(tokens) == ()


def test_fixed_relations_in_a_cycle_are_refused():
    tokens = [token(0, "ADP", "IN", 1, "fixed"), token(1, "ADP", "IN", 0, "fixed")]
    with pytest.raises(ValueError, match="cycle"):
        find_fixed_expressions(tokens)


def test_a_fixed_token_without_a_head_is_refused():
    with pytest.raises(ValueError, match="no head"):
        find_fixed_expressions([token(0, "ADP", "IN", None, "fixed")])


def test_members_map_to_their_expression():
    expression = FixedExpression((1, 2), 1, is_functional=True)
    assert map_fixed_members([expression]) == {1: expression, 2: expression}


def test_positions_must_count_from_zero_in_order():
    check_positions([token(0), token(1)])
    with pytest.raises(ValueError, match="has position 2"):
        check_positions([token(0), token(2)])


def reason(upos, xpos, language="en", *, is_fixed_member=False):
    tagged = token(0, upos, xpos)
    return get_function_reason(tagged, language, is_fixed_member=is_fixed_member)


def test_an_open_class_token_is_a_content_token_and_a_closed_one_is_not():
    assert reason("NOUN", "NN") is None
    assert reason("ADP", "IN") == CLOSED_CLASS_REASON
    assert reason("INTJ", "UH") is None
    assert reason("NUM", "CD") == CLOSED_CLASS_REASON


def test_a_pronoun_is_a_content_token_only_when_tagged_a_common_noun():
    # someone: PRON with PTB NN; it: PRON with PRP.
    assert reason("PRON", "NN") is None
    assert reason("PRON", "NNS") is None
    assert reason("PRON", "PRP") == CLOSED_CLASS_REASON
    assert reason("PRON", NOUN_TAG, "ja") is None
    assert reason("PRON", PRONOUN_TAG, "ja") == CLOSED_CLASS_REASON


def test_a_member_of_a_fixed_expression_is_a_function_token():
    assert reason("NOUN", "NN", is_fixed_member=True) == FIXED_MEMBER_REASON
    assert reason("ADP", "IN", is_fixed_member=True) == CLOSED_CLASS_REASON


def test_sudachi_affixes_punctuation_and_spaces_are_function_tokens():
    assert reason("NOUN", SUFFIX_TAG, "ja") == SUDACHI_AFFIX_REASON
    assert reason("NOUN", "接頭辞,*,*,*,*,*", "ja") == SUDACHI_AFFIX_REASON
    assert reason("NOUN", PUNCTUATION_TAG, "ja") == SUDACHI_PUNCTUATION_REASON
    assert reason("NOUN", SPACE_TAG, "ja") == SUDACHI_PUNCTUATION_REASON
    # 記号 is not among them: 記号-文字 holds letters used as words (デルタ).
    assert reason("NOUN", "記号,文字,*,*,*,*", "ja") is None
    assert reason("NOUN", NOUN_TAG, "ja") is None


def test_a_space_token_is_counted_with_punctuation_not_as_a_closed_class():
    # A 空白 token has no UPOS; its reason is Sudachi's class. A punctuation
    # mark tagged PUNCT is a closed class before step 2 is reached.
    assert reason("", SPACE_TAG, "ja") == SUDACHI_PUNCTUATION_REASON
    assert reason("PUNCT", PUNCTUATION_TAG, "ja") == CLOSED_CLASS_REASON


def closed(upos, xpos, language="en", *, is_fixed_member=False):
    tagged = token(0, upos, xpos)
    return is_closed_class(tagged, language, is_fixed_member=is_fixed_member)


def test_closed_class_tokens_are_closed_classes_fixed_members_and_punctuation():
    assert closed("ADP", "IN") is True
    assert closed("NOUN", "NN") is False
    assert closed("NOUN", "NN", is_fixed_member=True) is True
    assert closed("PRON", "NN") is False
    assert closed("PRON", "PRP") is True
    assert closed("NOUN", PUNCTUATION_TAG, "ja") is True
    # An affix is part of a word, not a closed-class token, whatever its UPOS
    # (的 is PART in UD Japanese GSD); a particle that is no affix is one.
    assert closed("NOUN", SUFFIX_TAG, "ja") is False
    assert closed("PART", "接尾辞,形状詞的,*,*,*,*", "ja") is False
    assert closed("PART", "助詞,終助詞,*,*,*,*", "ja") is True


def test_only_japanese_space_tokens_are_spaces():
    assert is_space(token(0, "", SPACE_TAG), "ja") is True
    assert is_space(token(0, "NOUN", NOUN_TAG), "ja") is False
    assert is_space(token(0, "NOUN", "NN"), "en") is False


def test_each_open_class_but_intj_gives_a_part_of_speech():
    expected = {
        "NOUN": "n",
        "PROPN": "n",
        "VERB": "v",
        "ADJ": "a",
        "ADV": "r",
        "INTJ": None,
        "ADP": None,
    }
    for upos, pos in expected.items():
        assert get_upos_pos(token(0, upos, "X"), "en") == pos


def test_a_pronoun_noun_gives_n_and_another_pronoun_none():
    assert get_upos_pos(token(0, "PRON", "NN"), "en") == "n"
    assert get_upos_pos(token(0, "PRON", "PRP"), "en") is None
    assert get_upos_pos(token(0, "PRON", NOUN_TAG), "ja") == "n"


def test_a_token_value_that_tokens_tsv_cannot_hold_is_refused_when_made():
    # A double quote, a tab or a line break cannot be written unquoted; an
    # apostrophe can.
    for base_form in ['"', "a\tb", "a\nb"]:
        with pytest.raises(ValueError, match="double quote"):
            make_token_with_base_form(base_form)
    assert make_token_with_base_form("'s").base_form == "'s"


def make_token_with_base_form(base_form):
    return Token(
        synset="00000010-n",
        segment_index=0,
        position=0,
        start=0,
        end=1,
        surface="x",
        base_form=base_form,
        normalized_form="",
        upos="PART",
        xpos="POS",
        head=None,
        relation="root",
        is_split=False,
    )
