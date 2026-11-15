"""A tiny PWN and JWN for running the preprocessing scripts in the tests.

PWN has five synsets, each with one headword and one segment; JWN lists
Japanese headwords under three of them. The files are written in the
formats of WNDB and wnjpn.db, as the readers in src/defgraph/build_graph
expect them:

| synset | PWN headword | PWN segment | JWN headword (src) | JWN segment |
|---|---|---|---|---|
| 00000001-n | dog | an animal that barks | 犬 (hand) | 吠える動物 |
| 00000002-n | animal | a hot dog or a dog | 動物 (hand) | 生き物 |
| 00000003-v | bark | make the sound of a dog | 吠える (mono) | 音を出す |
| 00000004-n | hot_dog | a sausage | | |
| 00000005-a | hot | warm | | |

The gloss of 00000001-n also holds a usage example, which the segment
leaves out. wnjpn.db also holds a Japanese row for 00000004-n, which has
no Japanese sense, as the real wnjpn.db does for about half of its
synsets: no JWN graph uses it. data.noun gives 00000002-n and
00000004-n an instance hypernym pointer ("@i"), so that, as in the real
files, a gloss follows a list of pointers that the readers pass over.
"""

import sqlite3
from pathlib import Path

LICENSE_LINE = "  1 This software and database is being provided to you, the LICENSEE\n"
# offset, part of speech, headword, gloss, segment
PWN_SYNSETS = (
    (
        "00000001",
        "n",
        "dog",
        'an animal that barks; "the dog barked"',
        "an animal that barks",
    ),
    ("00000002", "n", "animal", "a hot dog or a dog", "a hot dog or a dog"),
    ("00000003", "v", "bark", "make the sound of a dog", "make the sound of a dog"),
    ("00000004", "n", "hot_dog", "a sausage", "a sausage"),
    ("00000005", "a", "hot", "warm", "warm"),
)
# headword, part of speech, synset, src, segment
JWN_SENSES = (
    ("犬", "n", "00000001-n", "hand", "吠える動物"),
    ("動物", "n", "00000002-n", "hand", "生き物"),
    ("吠える", "v", "00000003-v", "mono", "音を出す"),
)
# synset, segment: Japanese rows of synsets without a Japanese sense
JWN_ROWS_WITHOUT_SENSE = (("00000004-n", "ソーセージ"),)
FILE_WORDS = {"n": "noun", "v": "verb", "a": "adj", "r": "adv"}
INSTANCE_SYNSETS = frozenset({"00000002-n", "00000004-n"})


def write_wndb(dict_dir: Path) -> None:
    """Write the index, data and (empty) exception files of the tiny PWN."""
    dict_dir.mkdir(parents=True)
    index_lines = dict.fromkeys(FILE_WORDS, LICENSE_LINE)
    data_lines = dict.fromkeys(FILE_WORDS, LICENSE_LINE)
    for offset, pos, headword, gloss, _segment in PWN_SYNSETS:
        index_lines[pos] += f"{headword} {pos} 1 0 1 0 {offset}  \n"
        pointers = "000"
        if f"{offset}-{pos}" in INSTANCE_SYNSETS:
            pointers = "001 @i 00000099 n 0000"
        data_lines[pos] += f"{offset} 05 {pos} 01 {headword} 0 {pointers} | {gloss}  \n"
    for pos, word in FILE_WORDS.items():
        index_path = dict_dir / f"index.{word}"
        index_path.write_text(index_lines[pos], encoding="utf-8", newline="\n")
        data_path = dict_dir / f"data.{word}"
        data_path.write_text(data_lines[pos], encoding="utf-8", newline="\n")
        (dict_dir / f"{word}.exc").write_text("", encoding="utf-8")


def write_database(db_path: Path) -> None:
    """Write wnjpn.db of the tiny JWN, with the English rows of the tiny PWN."""
    db_path.parent.mkdir(parents=True)
    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        create table word (wordid integer primary key, lang text, lemma text,
                           pron text, pos text);
        create table sense (synset text, wordid integer, lang text, rank text,
                            lexid integer, freq integer, src text);
        create table synset_def (synset text, lang text, def text, sid text);
        """
    )
    for offset, pos, _headword, gloss, segment in PWN_SYNSETS:
        synset = f"{offset}-{pos}"
        rows = [(synset, "eng", gloss, "0"), (synset, "eng", segment, "0")]
        connection.executemany("insert into synset_def values (?, ?, ?, ?)", rows)
    for wordid, (headword, pos, synset, source, segment) in enumerate(JWN_SENSES):
        connection.execute(
            "insert into word values (?, 'jpn', ?, null, ?)", (wordid, headword, pos)
        )
        connection.execute(
            "insert into sense values (?, ?, 'jpn', null, null, null, ?)",
            (synset, wordid, source),
        )
        connection.execute(
            "insert into synset_def values (?, 'jpn', ?, '0')", (synset, segment)
        )
    for synset, segment in JWN_ROWS_WITHOUT_SENSE:
        connection.execute(
            "insert into synset_def values (?, 'jpn', ?, '0')", (synset, segment)
        )
    connection.commit()
    connection.close()


def write_raw_dir(raw_dir: Path) -> None:
    """Write the tiny dictionaries as raw_dir/jwn/wnjpn.db and raw_dir/pwn/dict."""
    write_wndb(raw_dir / "pwn" / "dict")
    write_database(raw_dir / "jwn" / "wnjpn.db")
