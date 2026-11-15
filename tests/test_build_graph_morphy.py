"""Tests for src/defgraph/build_graph/morphy.py.

Each expected value is worked out by hand from WordNet 3.0's lib/morph.c
(morphstr, morphword, wordbase and strend), on headwords and exception
lists written in the test.
"""

import pytest

from defgraph.build_graph.morphy import find_morphy_bases, split_parts


def bases(word, pos, lemmas, exception_list=None):
    return find_morphy_bases(word, pos, set(lemmas), exception_list or {})


def test_a_regular_plural_loses_its_s():
    assert bases("dogs", "n", {"dog"}) == ("dog",)
    assert bases("Dogs", "n", {"dog"}) == ("dog",)


def test_no_base_form_is_given_when_no_rule_reaches_a_headword():
    assert bases("dogs", "n", {"cat"}) == ()


def test_a_listed_word_gets_every_listed_base_form_unchecked():
    # morphstr returns the listed forms without asking is_defined.
    assert bases("geese", "n", set(), {"geese": ("goose",)}) == ("goose",)
    assert bases("axes", "n", {"ax"}, {"axes": ("ax", "axis")}) == ("ax", "axis")


def test_a_listed_word_never_gets_the_rules():
    # verb.exc lists "feed feed fee". Its first form is the word itself, so
    # morphstr goes on to morphword, which returns that form again: no base
    # form. The rule ed -> e would have given fee.
    exception_list = {"feed": ("feed", "fee")}
    assert bases("feed", "v", {"fee", "feed"}, exception_list) == ()
    assert bases("feed", "v", {"fee", "feed"}) == ("fee",)


def test_a_noun_ending_in_ss_gets_no_rule():
    # glass: the rule s -> "" would give glas.
    assert bases("glass", "n", {"glas"}) == ()
    assert bases("glasses", "n", {"glass"}) == ("glass",)


def test_a_noun_of_two_letters_gets_no_rule_and_one_of_three_does():
    assert bases("as", "n", {"a"}) == ()
    assert bases("ads", "n", {"ad"}) == ("ad",)


def test_a_noun_ending_in_ful_is_reduced_without_it_and_gets_it_back():
    # spoonsful -> spoons -> spoon (a headword) -> spoonful. morphword asks
    # is_defined of spoon, not of spoonful.
    assert bases("spoonsful", "n", {"spoon"}) == ("spoonful",)
    # handful -> hand, to which no rule applies.
    assert bases("handful", "n", {"hand"}) == ()


def test_an_adverb_uses_the_exception_list_only():
    assert bases("faster", "r", {"fast"}) == ()
    assert bases("faster", "r", {"fast"}, {"faster": ("fast",)}) == ("fast",)


def test_the_rules_are_tried_in_table_order():
    # Adjectives: er -> "" comes before er -> e.
    assert bases("later", "a", {"lat", "late"}) == ("lat",)
    assert bases("later", "a", {"late"}) == ("late",)
    # Verbs: s -> "" (trie) comes before ies -> y (try).
    assert bases("tries", "v", {"trie", "try"}) == ("trie",)
    assert bases("tries", "v", {"try"}) == ("try",)


def test_a_suffix_must_be_shorter_than_the_word():
    # strend refuses a suffix as long as the word: ies -> y does not apply
    # to "ies", but s -> "" does.
    assert bases("ies", "v", {"y"}) == ()
    assert bases("ies", "v", {"ie"}) == ("ie",)


def test_the_whole_text_is_tried_before_its_parts():
    assert bases("hot dogs", "n", {"hot_dog"}) == ("hot_dog",)


def test_each_part_is_reduced_and_the_result_must_be_a_headword():
    lemmas = {"brother", "brother-in-law"}
    assert bases("brothers-in-law", "n", lemmas) == ("brother-in-law",)
    assert bases("brothers-in-law", "n", {"brother"}) == ()


def test_a_run_of_separators_is_cut_once():
    assert split_parts("a--b") == (["a", "-b"], ["-"])
    assert split_parts("x-ray_tube") == (["x", "ray", "tube"], ["-", "_"])
    assert split_parts("dog") == (["dog"], [])


def test_a_verb_of_several_words_with_a_preposition_is_refused():
    with pytest.raises(ValueError, match="morphprep"):
        bases("looks at", "v", {"look_at"})
    assert bases("looks_good", "v", {"look", "look_good"}) == ("look_good",)


def test_a_word_is_cut_at_its_first_parenthesis():
    # strtolower ends the string at "(": "dogs(a)" is read as "dogs".
    assert bases("dogs(a)", "n", {"dog"}) == ("dog",)
    assert bases("dogs", "n", {"dog"}) == ("dog",)
    assert bases("(a)", "n", {"a"}) == ()
