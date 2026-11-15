"""Tests for src/defgraph/build_graph/wndb.py and jwn_db.py.

The small inputs are written by hand in each test; the expected values are
read off them by hand. The tests marked needs_data compare the real files
with published counts: PWN 3.0 has 155,287 words (lemma, part of speech),
206,941 senses and 117,659 synsets (WordNet 3.0 statistics), and JWN 1.1
has 93,834 Japanese words (its release notes); data_sources.md records
389,913 synset_def rows in all.
"""

import sqlite3
from pathlib import Path

import pytest

from defgraph.build_graph.jwn_db import read_definition_rows, read_jwn_senses
from defgraph.build_graph.wndb import (
    PwnSense,
    parse_data_line,
    parse_index_line,
    read_exception_lists,
    read_glosses,
    read_pwn_senses,
)

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
LICENSE_LINE = "  1 This software and database is being provided to you, the LICENSEE\n"


def write_wndb(folder: Path, files: dict[str, str]) -> None:
    for name in ["index.noun", "index.verb", "index.adj", "index.adv"]:
        (folder / name).write_text(LICENSE_LINE + files.get(name, ""), encoding="utf-8")


def test_an_index_line_gives_its_senses_in_order_and_marks_the_first():
    line = "dog n 2 3 @ ~ #m 2 1 02084071 10114209  \n"
    assert parse_index_line(line, "n") == [
        PwnSense("dog", "n", "02084071-n", is_first=True),
        PwnSense("dog", "n", "10114209-n", is_first=False),
    ]


def test_an_index_line_without_pointers_is_read_too():
    assert parse_index_line("hot_dog n 1 0 1 0 07697537  \n", "n") == [
        PwnSense("hot_dog", "n", "07697537-n", is_first=True)
    ]


def test_an_index_line_of_another_part_of_speech_is_refused():
    with pytest.raises(ValueError, match="part of speech"):
        parse_index_line("dog v 1 0 1 0 02084071  \n", "n")


def test_an_index_line_whose_synset_count_does_not_match_is_refused():
    with pytest.raises(ValueError, match="1 of 2 synsets"):
        parse_index_line("dog n 2 0 2 0 02084071  \n", "n")


def test_the_index_files_are_read_by_part_of_speech_without_the_license(tmp_path):
    write_wndb(
        tmp_path,
        {
            "index.verb": "bark v 1 0 1 0 01047745  \n",
            "index.noun": "bark n 1 0 1 0 13162297  \ndog n 1 0 1 1 02084071  \n",
        },
    )
    assert read_pwn_senses(tmp_path) == (
        PwnSense("bark", "n", "13162297-n", is_first=True),
        PwnSense("dog", "n", "02084071-n", is_first=True),
        PwnSense("bark", "v", "01047745-v", is_first=True),
    )


def test_a_data_line_gives_its_synset_and_its_stripped_gloss():
    line = "02084071 05 n 02 dog 0 domestic_dog 0 000 | a member of the genus Canis  \n"
    assert parse_data_line(line) == ("02084071-n", "a member of the genus Canis")


def test_an_adjective_satellite_is_named_as_an_adjective():
    line = "00001740 00 s 01 able 0 000 | (usually followed by `to') having the means\n"
    assert parse_data_line(line)[0] == "00001740-a"


def test_the_data_files_give_every_gloss(tmp_path):
    for name in ["data.noun", "data.verb", "data.adj", "data.adv"]:
        (tmp_path / name).write_text(LICENSE_LINE, encoding="utf-8")
    (tmp_path / "data.adv").write_text(
        LICENSE_LINE + "00001740 02 r 01 well 0 000 | in a good way \n",
        encoding="utf-8",
    )
    assert read_glosses(tmp_path) == {"00001740-r": "in a good way"}


def test_an_exception_list_keeps_every_base_form_in_file_order(tmp_path):
    for name in ["noun.exc", "verb.exc", "adj.exc", "adv.exc"]:
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "adj.exc").write_text(
        "better good well\nbetter fine\n", encoding="utf-8"
    )
    assert read_exception_lists(tmp_path)["a"] == {"better": ("good", "well", "fine")}
    assert read_exception_lists(tmp_path)["n"] == {}


def make_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        create table word (wordid integer primary key, lang text, lemma text,
                           pron text, pos text);
        create table sense (synset text, wordid integer, lang text, rank text,
                            lexid integer, freq integer, src text);
        create table synset_def (synset text, lang text, def text, sid text);
        insert into word values (1, 'jpn', '犬', null, 'n');
        insert into word values (2, 'jpn', 'イヌ', null, 'n');
        insert into word values (3, 'eng', 'dog', null, 'n');
        insert into sense values ('02084071-n', 1, 'jpn', null, null, null, 'hand');
        insert into sense values ('02084071-n', 2, 'jpn', null, null, null, 'mono');
        insert into sense values ('02084071-n', 3, 'eng', '0', 1, 1, 'eng-30');
        insert into synset_def values ('02084071-n', 'eng', 'a member of; "x"', '0');
        insert into synset_def values ('02084071-n', 'jpn', 'イヌ属の一員', '0');
        insert into synset_def values ('02084071-n', 'eng', 'a member of', '0');
        """
    )
    connection.commit()
    connection.close()


def test_only_japanese_senses_are_read_and_hand_ones_are_checked(tmp_path):
    database = tmp_path / "wnjpn.db"
    make_database(database)
    senses = read_jwn_senses(database)
    assert [(s.lemma, s.synset, s.is_checked) for s in senses] == [
        ("イヌ", "02084071-n", False),
        ("犬", "02084071-n", True),
    ]


def test_the_definition_rows_of_one_language_are_read_in_table_order(tmp_path):
    database = tmp_path / "wnjpn.db"
    make_database(database)
    english = read_definition_rows(database, "pwn")
    assert [(row.text, row.row_order) for row in english] == [
        ('a member of; "x"', 1),
        ("a member of", 3),
    ]
    assert [row.text for row in read_definition_rows(database, "jwn")] == [
        "イヌ属の一員"
    ]


@pytest.mark.needs_data
def test_the_real_index_files_give_the_published_counts():
    senses = read_pwn_senses(RAW / "pwn" / "dict")
    assert len(senses) == 206941
    assert len({(sense.lemma, sense.pos) for sense in senses}) == 155287
    assert sum(sense.is_first for sense in senses) == 155287


@pytest.mark.needs_data
def test_the_real_data_files_give_every_synset():
    assert len(read_glosses(RAW / "pwn" / "dict")) == 117659


@pytest.mark.needs_data
def test_the_real_database_gives_the_published_japanese_words_and_every_row():
    database = RAW / "jwn" / "wnjpn.db"
    senses = read_jwn_senses(database)
    assert len({(sense.lemma, sense.pos) for sense in senses}) == 93834
    english = read_definition_rows(database, "pwn")
    japanese = read_definition_rows(database, "jwn")
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    image_rows = connection.execute(
        "select count(*) from synset_def where lang = 'img'"
    ).fetchone()[0]
    connection.close()
    assert len(english) + len(japanese) + image_rows == 389913
