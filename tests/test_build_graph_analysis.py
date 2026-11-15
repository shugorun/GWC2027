"""Tests for src/defgraph/build_graph/analysis.py, analysis_io.py and tokens.py.

The stored analysis is written and read back on tokens written by hand.
The tests marked needs_data run the real models on short segments; their
expectations are the conventions the design relies on, checked by people
in the UD treebanks and the Sudachi documentation: the light verb する is
AUX, a subsidiary verb after て is attached by fixed, Sudachi without
IgnoreYomiganaPlugin keeps a bracketed reading apart, and the verb hint
leaves no trace in a verb segment's tokens.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from defgraph.build_graph.analysis import (
    EnglishAnalyzer,
    JapaneseAnalyzer,
    _read_lemma,
    check_device,
)
from defgraph.build_graph.analysis_io import (
    EVENTS_HEADER,
    TOKENS_HEADER,
    get_analysis_dir,
    read_events,
    read_tokens,
    write_events,
    write_tokens,
)
from defgraph.build_graph.events import UNSTORABLE_LEMMAS, Event
from defgraph.build_graph.tokens import Token
from defgraph.graph.types import Segment

STANZA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "stanza"


def token(position, start, end, surface, **values):
    fields = {
        "synset": "00000010-n",
        "segment_index": 0,
        "position": position,
        "start": start,
        "end": end,
        "surface": surface,
        "base_form": surface,
        "normalized_form": "",
        "upos": "NOUN",
        "xpos": "NN",
        "head": None,
        "relation": "root",
        "is_split": False,
    }
    fields.update(values)
    return Token(**fields)


def test_the_stored_analysis_is_read_back_as_it_was_written(tmp_path):
    tokens = (
        token(0, 0, 3, "dog", head=None),
        token(1, 4, 6, "'s", upos="PART", xpos="POS", head=0, relation="case"),
        token(2, 7, 8, " ", upos="", xpos="", relation="", is_split=True),
    )
    write_tokens(tmp_path, tokens)
    assert read_tokens(tmp_path) == tokens
    first_line = (tmp_path / "tokens.tsv").read_bytes().split(b"\r\n")[0]
    assert first_line.decode("utf-8").split("\t") == list(TOKENS_HEADER)


def test_a_stored_analysis_with_another_header_is_refused(tmp_path):
    (tmp_path / "tokens.tsv").write_bytes(b"synset\tposition\r\n")
    with pytest.raises(ValueError, match="header"):
        read_tokens(tmp_path)


def test_a_stored_row_with_too_few_values_is_refused(tmp_path):
    header = "\t".join(TOKENS_HEADER)
    (tmp_path / "tokens.tsv").write_bytes(f"{header}\r\na\tb\r\n".encode())
    with pytest.raises(ValueError, match="a row of 2 values"):
        read_tokens(tmp_path)


def test_events_are_written_sorted_and_read_back(tmp_path):
    later = Event("00000020-n", 0, "verb hints")
    earlier = Event("00000010-n", 1, "fallbacks", "dogs", "dog", "n")
    write_events(tmp_path, [later, earlier])
    assert read_events(tmp_path) == (earlier, later)
    first_line = (tmp_path / "events.tsv").read_bytes().split(b"\r\n")[0]
    assert first_line.decode("utf-8").split("\t") == list(EVENTS_HEADER)


def test_stored_events_with_another_header_are_refused(tmp_path):
    (tmp_path / "events.tsv").write_bytes(b"synset\tname\r\n")
    with pytest.raises(ValueError, match="header"):
        read_events(tmp_path)


def report_no_device():
    return False


def report_a_device():
    return True


def test_the_gpu_is_refused_when_torch_sees_no_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", report_no_device)
    with pytest.raises(ValueError, match="sees no CUDA device"):
        check_device(is_on_gpu=True)
    # The CPU needs no CUDA device.
    check_device(is_on_gpu=False)


def test_the_gpu_is_accepted_when_torch_sees_a_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", report_a_device)
    check_device(is_on_gpu=True)


def test_a_lemma_that_tokens_tsv_cannot_hold_falls_back_to_the_surface():
    # Stanza writes the lemma of a double prime (U+2033) as a double quote.
    segment = Segment("00000010-n", 0, "6\N{DOUBLE PRIME} long")
    events = []
    word = SimpleNamespace(lemma='"', text="\N{DOUBLE PRIME}")
    assert _read_lemma(word, segment, events) == "\N{DOUBLE PRIME}"
    assert [event.name for event in events] == [UNSTORABLE_LEMMAS]
    events = []
    word = SimpleNamespace(lemma="long", text="long")
    assert _read_lemma(word, segment, events) == "long"
    assert events == []


def test_the_analysis_folder_is_under_the_build_graph_stage():
    assert get_analysis_dir(Path("results"), "jwn") == Path(
        "results/build_graph/analysis/jwn"
    )


def test_a_token_reads_its_sudachi_levels_and_its_relation_without_subtype():
    sudachi = token(
        0, 0, 1, "犬", xpos="名詞,普通名詞,一般,*,*,*", relation="nmod:poss"
    )
    assert sudachi.get_sudachi_classes()[:2] == ("名詞", "普通名詞")
    assert sudachi.get_base_relation() == "nmod"


@pytest.fixture(scope="module")
def japanese():
    return JapaneseAnalyzer(STANZA_DIR, is_on_gpu=False)


@pytest.fixture(scope="module")
def english():
    return EnglishAnalyzer(STANZA_DIR, has_verb_hint=True, is_on_gpu=False)


def by_surface(tokens):
    return {t.surface: t for t in tokens}


@pytest.mark.needs_data
def test_the_light_verb_is_aux_and_the_verbal_noun_a_verb(japanese):
    tokens = japanese.analyze([Segment("00000010-v", 0, "敵に報復する")], [])
    words = by_surface(tokens)
    assert words["報復"].upos == "VERB"
    assert words["する"].upos == "AUX"


@pytest.mark.needs_data
def test_a_subsidiary_verb_after_te_is_attached_by_fixed(japanese):
    tokens = japanese.analyze([Segment("00000010-v", 0, "本を読んでいる")], [])
    assert by_surface(tokens)["いる"].relation == "fixed"


@pytest.mark.needs_data
def test_a_bracketed_reading_stays_apart_from_the_word_before(japanese):
    left, right = "\N{FULLWIDTH LEFT PARENTHESIS}", "\N{FULLWIDTH RIGHT PARENTHESIS}"
    segment = Segment("00000010-n", 0, f"電流{left}アンペア{right}")
    tokens = japanese.analyze([segment], [])
    assert [t.surface for t in tokens] == ["電流", left, "アンペア", right]


@pytest.mark.needs_data
def test_empty_sudachi_tokens_are_left_out_and_counted(japanese):
    events = []
    tokens = japanese.analyze([Segment("00000010-n", 0, "雨…晴れ")], events)
    assert all(t.start < t.end for t in tokens)
    assert [e.name for e in events] == ["empty Sudachi tokens left out"] * 2


@pytest.mark.needs_data
def test_japanese_spaces_have_no_head_and_offsets_fit_the_text(japanese):
    segment = Segment("00000010-n", 0, "エテルレッド　アンレディの息子")
    tokens = japanese.analyze([segment], [])
    spaces = [t for t in tokens if t.surface == "\N{IDEOGRAPHIC SPACE}"]
    assert len(spaces) == 1
    assert spaces[0].head is None
    assert spaces[0].upos == ""
    assert all(segment.segment[t.start : t.end] == t.surface for t in tokens)


@pytest.mark.needs_data
def test_the_verb_hint_leaves_no_trace_in_a_verb_segment(english):
    events = []
    tokens = english.analyze([Segment("00000010-v", 0, "supply with food")], events)
    assert tokens[0].surface == "supply"
    assert (tokens[0].start, tokens[0].end, tokens[0].position) == (0, 6, 0)
    assert tokens[0].upos == "VERB"
    assert [e.name for e in events] == ["verb hints"]


@pytest.mark.needs_data
def test_a_verb_segment_gets_no_hint_when_the_analyzer_has_none():
    # Wiktionary: the definition already begins with To, which stays a
    # token of its own at position 0, and no hint is counted.
    analyzer = EnglishAnalyzer(STANZA_DIR, has_verb_hint=False, is_on_gpu=False)
    events = []
    segment = Segment("00000010-v", 0, "To supply with food.")
    tokens = analyzer.analyze([segment], events)
    assert tokens[0].surface == "To"
    assert (tokens[0].start, tokens[0].end, tokens[0].position) == (0, 2, 0)
    assert tokens[1].surface == "supply"
    assert events == []


@pytest.mark.needs_data
def test_a_noun_segment_gets_no_hint(english):
    events = []
    tokens = english.analyze([Segment("00000010-n", 0, "a supply of food")], events)
    assert tokens[1].surface == "supply"
    assert events == []


@pytest.mark.needs_data
def test_the_words_of_a_multi_word_token_get_their_own_offsets(english):
    segment = Segment("00000010-n", 0, "someone's pet")
    tokens = english.analyze([segment], [])
    assert [(t.surface, t.start, t.end) for t in tokens[:2]] == [
        ("someone", 0, 7),
        ("'s", 7, 9),
    ]


@pytest.mark.needs_data
def test_a_batch_gives_each_segment_its_own_positions(english):
    segments = [
        Segment("00000010-n", 0, "a dog"),
        Segment("00000020-v", 1, "bark loudly"),
    ]
    tokens = english.analyze(segments, [])
    assert [(t.synset, t.position, t.surface) for t in tokens] == [
        ("00000010-n", 0, "a"),
        ("00000010-n", 1, "dog"),
        ("00000020-v", 0, "bark"),
        ("00000020-v", 1, "loudly"),
    ]
