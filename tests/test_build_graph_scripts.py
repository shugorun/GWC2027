"""Tests for the scripts 01_analyze_definitions.py and 02_build_graph.py.

Both run on the tiny dictionaries of tiny_dictionaries.py. For build_graph,
the stored analysis is the one written by hand in tiny_analysis.py, and the
expected edges and counts are worked out by hand in the comments. The tests marked
needs_data run the analyzers on the tiny dictionaries with the real
Stanza models.
"""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from defgraph.build_graph.analysis_io import ANALYSIS_RUN_RECORD, get_analysis_dir
from tiny_analysis import BUILD_SCRIPT, REPOSITORY, run_build, write_analysis
from tiny_dictionaries import write_raw_dir

ANALYZE_SCRIPT = REPOSITORY / "scripts" / "graphs" / "01_analyze_definitions.py"
STANZA_DIR = REPOSITORY / "data" / "raw" / "stanza"


def rerun_build(folder, seed="0"):
    """Run graphs/02_build_graph.py again on the inputs run_build wrote under folder."""
    environment = dict(os.environ, PYTHONHASHSEED=seed)
    command = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--raw-dir",
        str(folder / "raw"),
        "--results-dir",
        str(folder / "results"),
        "--processed-dir",
        str(folder / "processed"),
    ]
    return subprocess.run(
        command, capture_output=True, text=True, check=True, env=environment
    )


def read_rows(path):
    return path.read_bytes().decode("utf-8").split("\r\n")[:-1]


def test_build_graph_writes_the_hand_worked_edges(tmp_path):
    run_build(tmp_path)
    processed = tmp_path / "processed"
    # L1: animal and barks (bark) in dog's segment; hot dog (hot_dog) and dog
    # in animal's; dog in bark's.
    assert read_rows(processed / "pwn" / "all" / "L1" / "edges.tsv") == [
        "source_lemma\tsource_pos\ttarget_lemma\ttarget_pos",
        "animal\tn\tdog\tn",
        "dog\tn\tanimal\tn",
        "dog\tn\tbark\tv",
        "hot_dog\tn\tanimal\tn",
        "bark\tv\tdog\tn",
    ]
    # L0: hot (a) instead of hot_dog.
    assert read_rows(processed / "pwn" / "all" / "L0" / "edges.tsv") == [
        "source_lemma\tsource_pos\ttarget_lemma\ttarget_pos",
        "hot\ta\tanimal\tn",
        "animal\tn\tdog\tn",
        "dog\tn\tanimal\tn",
        "dog\tn\tbark\tv",
        "bark\tv\tdog\tn",
    ]
    # 吠える and 動物 in 犬's segment; nothing in the other two.
    assert read_rows(processed / "jwn" / "all" / "L1" / "edges.tsv") == [
        "source_lemma\tsource_pos\ttarget_lemma\ttarget_pos",
        "動物\tn\t犬\tn",
        "吠える\tv\t犬\tn",
    ]


def test_build_graph_writes_the_hand_worked_counts(tmp_path):
    run_build(tmp_path)
    out_dir = tmp_path / "results" / "build_graph" / "pwn" / "all" / "L1"
    # Closed-class tokens: an, that | a, or, a | the, of, a | a = 9. One-token
    # mentions: animal, barks | dog | dog = 4; one span: hot dog. No
    # headword: make, sound, sausage, warm. One verb hint (stored). Every
    # other rule of a PWN graph never applies here: no row has spaces at its
    # ends or an entity, no synset has nine segments, no key falls back, no
    # pronoun is a noun (that is WDT), and no span spelling a headword fails.
    assert read_rows(out_dir / "counts.tsv") == [
        "name\tvalue",
        "fallback: morphy key\t0",
        "fallback: other part of speech\t0",
        "fallback: span center without part of speech\t0",
        "fallback: span key as written\t0",
        "fallback: span other part of speech\t0",
        "fallback: surface key\t0",
        "function tokens: closed class\t9",
        "function tokens: member of a fixed expression\t0",
        "mentions of a span with a content token\t1",
        "mentions of a whole fixed expression\t0",
        "mentions of one token\t4",
        "multi-word token words split\t0",
        "nine-segment synsets not found in the gloss\t0",
        "pronouns made content tokens\t0",
        "rows stripped\t0",
        "rows with entities restored\t0",
        "segments lost to the nine-row limit\t0",
        "spans passed over: a closed-class token's head outside\t0",
        "spans passed over: no content token\t0",
        "spans passed over: no part of speech\t0",
        "spans passed over: part of a fixed expression\t0",
        "synsets cut at nine segments\t0",
        "tokens attached to the verb hint\t0",
        "unmatched: no headword\t4",
        "unmatched: no part of speech\t0",
        "unmatched: several parts of speech\t0",
        "verb hints\t1",
        "words without a Stanza language-specific tag\t0",
        "words without a Stanza lemma (surface used)\t0",
    ]
    assert read_rows(out_dir / "unmatched.tsv") == [
        "reason\tform\tupos\tcount",
        "unmatched: no headword\tmake\tVERB\t1",
        "unmatched: no headword\tsausage\tNOUN\t1",
        "unmatched: no headword\tsound\tNOUN\t1",
        "unmatched: no headword\twarm\tADJ\t1",
    ]
    assert read_rows(out_dir / "fallbacks.tsv") == ["kind\tform\tlemma\tpos\tcount"]


def test_a_smaller_sense_selection_counts_the_mentions_it_drops(tmp_path):
    run_build(tmp_path)
    results = tmp_path / "results" / "build_graph"
    # pwn/shared keeps dog, animal and bark: hot_dog in animal's segment is
    # dropped. jwn/checked keeps 犬 and 動物: 吠える in 犬's segment is.
    for graph_path in ["pwn/shared/L1", "jwn/checked/L0"]:
        rows = read_rows(results / graph_path / "counts.tsv")
        assert "mentions dropped: headword not a node\t1" in rows
    all_rows = read_rows(results / "pwn" / "all" / "L1" / "counts.tsv")
    assert not any(row.startswith("mentions dropped") for row in all_rows)


def test_a_smaller_sense_selection_counts_its_own_mentions(tmp_path):
    run_build(tmp_path)
    out_dir = tmp_path / "results" / "build_graph" / "pwn" / "shared" / "L1"
    # pwn/shared keeps the segments of dog, animal and bark. Its mentions:
    # animal, barks | dog | dog = 4 of one token; the span hot dog stands
    # for hot_dog, no node, so it is dropped, not counted as a mention.
    # Closed-class tokens: 2 + 3 + 3 = 8; no headword: make, sound.
    rows = read_rows(out_dir / "counts.tsv")
    assert "mentions of one token\t4" in rows
    assert "mentions of a span with a content token\t0" in rows
    assert "mentions dropped: headword not a node\t1" in rows
    assert "function tokens: closed class\t8" in rows
    assert "unmatched: no headword\t2" in rows
    mention_rows = read_rows(
        tmp_path / "processed" / "pwn" / "shared" / "L1" / "mentions.tsv"
    )
    assert len(mention_rows) - 1 == 4


def test_each_graph_folder_has_its_files_and_a_manifest_naming_its_run_record(
    tmp_path,
):
    run_build(tmp_path)
    graph_dir = tmp_path / "processed" / "jwn" / "checked" / "L1"
    names = sorted(path.name for path in graph_dir.iterdir())
    assert names == [
        "build_graph.run.json",
        "edges.tsv",
        "graph.json",
        "mentions.tsv",
        "nodes.tsv",
        "segments.tsv",
        "senses.tsv",
    ]
    manifest = json.loads((graph_dir / "graph.json").read_text(encoding="utf-8"))
    assert manifest["run_record"] == "build_graph.run.json"
    record = json.loads((graph_dir / "build_graph.run.json").read_text("utf-8"))
    assert record["inputs"]["stanza/pwn/model.pt"] == "0" * 64
    tokens_path = (
        tmp_path / "results" / "build_graph" / "analysis" / "jwn" / "tokens.tsv"
    )
    tokens_sha256 = hashlib.sha256(tokens_path.read_bytes()).hexdigest()
    assert record["inputs"][tokens_path.as_posix()] == tokens_sha256


def test_build_graph_gives_the_same_bytes_whatever_the_hash_seed(tmp_path):
    for seed in ["0", "12345"]:
        run_build(tmp_path / seed, seed)
    first_files = {}
    for path in sorted((tmp_path / "0").rglob("*")):
        if path.is_file() and not path.name.endswith(".run.json"):
            first_files[path.relative_to(tmp_path / "0")] = path.read_bytes()
    assert len(first_files) > 50
    for relative_path, file_bytes in first_files.items():
        assert (tmp_path / "12345" / relative_path).read_bytes() == file_bytes


def test_build_graph_refuses_an_analysis_of_another_database(tmp_path):
    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    write_raw_dir(raw_dir)
    write_analysis(results_dir, raw_dir)
    record_path = get_analysis_dir(results_dir, "jwn") / ANALYSIS_RUN_RECORD
    database = (raw_dir / "jwn" / "wnjpn.db").as_posix()
    record = {"inputs": {database: "f" * 64}}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    command = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--raw-dir",
        str(raw_dir),
        "--results-dir",
        str(results_dir),
        "--processed-dir",
        str(tmp_path / "processed"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "the jwn analysis read another" in result.stderr
    assert not (tmp_path / "processed").exists()


def test_build_graph_refuses_an_analysis_of_other_segments(tmp_path):
    # The analysis is stored, then a PWN segment changes in wnjpn.db: the
    # build must stop, however the paths of the two runs are spelled.
    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    write_raw_dir(raw_dir)
    write_analysis(results_dir, raw_dir)
    # The analysis named the database by a relative path, the build by an
    # absolute one, so comparing the inputs by path cannot see the change.
    for dictionary in ["jwn", "pwn"]:
        record_path = get_analysis_dir(results_dir, dictionary) / ANALYSIS_RUN_RECORD
        record = {"inputs": {"raw/jwn/wnjpn.db": "0" * 64}}
        record_path.write_text(json.dumps(record), encoding="utf-8")
    connection = sqlite3.connect(raw_dir / "jwn" / "wnjpn.db")
    connection.execute(
        "update synset_def set def = 'a sausage roll'"
        " where synset = '00000004-n' and lang = 'eng' and def = 'a sausage'"
        " and rowid = (select max(rowid) from synset_def"
        " where synset = '00000004-n' and lang = 'eng')"
    )
    connection.commit()
    connection.close()
    command = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--raw-dir",
        str(raw_dir),
        "--results-dir",
        str(results_dir),
        "--processed-dir",
        str(tmp_path / "processed"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "was made from other segments" in result.stderr
    assert not (tmp_path / "processed").exists()


def run_analysis(folder, dictionary, seed):
    """Run 01_analyze_definitions.py on the tiny dictionaries with the real models."""
    raw_dir = folder / "raw"
    if not raw_dir.exists():
        write_raw_dir(raw_dir)
    environment = dict(os.environ, PYTHONHASHSEED=seed)
    command = [
        sys.executable,
        str(ANALYZE_SCRIPT),
        "--dictionary",
        dictionary,
        "--raw-dir",
        str(raw_dir),
        "--stanza-dir",
        str(STANZA_DIR),
        "--results-dir",
        str(folder / "results"),
        "--thread-count",
        "1",
    ]
    subprocess.run(command, capture_output=True, text=True, check=True, env=environment)
    return get_analysis_dir(folder / "results", dictionary)


@pytest.mark.needs_data
@pytest.mark.parametrize("dictionary", ["jwn", "pwn"])
def test_the_analysis_gives_the_same_bytes_whatever_the_hash_seed(tmp_path, dictionary):
    first_dir = run_analysis(tmp_path / "0", dictionary, "0")
    second_dir = run_analysis(tmp_path / "12345", dictionary, "12345")
    names = ["segments.tsv", "tokens.tsv", "events.tsv"]
    if dictionary == "jwn":
        names.append("sudachi_config.json")
    for name in names:
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()
    record = json.loads((first_dir / ANALYSIS_RUN_RECORD).read_text("utf-8"))
    assert any(path.endswith(".pt") for path in record["inputs"])


@pytest.mark.needs_data
def test_the_english_analysis_records_the_verb_hint_of_the_verb_synset(tmp_path):
    analysis_dir = run_analysis(tmp_path, "pwn", "0")
    rows = read_rows(analysis_dir / "events.tsv")
    assert "00000003-v\t0\tverb hints\t\t\t" in rows
    token_rows = read_rows(analysis_dir / "tokens.tsv")
    # make the sound of a dog: six tokens, the hint gone.
    assert sum(row.startswith("00000003-v\t") for row in token_rows) == 6


def test_a_rerun_removes_the_partial_files_a_stopped_run_left(tmp_path):
    run_build(tmp_path)
    graph_dir = tmp_path / "processed" / "pwn" / "shared" / "L1"
    (graph_dir / "graph.json.partial").write_bytes(b"cut")
    rerun_build(tmp_path)
    assert not (graph_dir / "graph.json.partial").exists()
    assert (graph_dir / "graph.json").exists()


def test_a_rerun_that_stops_while_clearing_leaves_no_graph_readable(tmp_path):
    # A folder named like a partial file cannot be deleted as a file, so the
    # second run stops while clearing; by then every manifest is gone, and
    # no reader accepts a graph of the first run next to the second's.
    run_build(tmp_path)
    blocker = tmp_path / "processed" / "pwn" / "shared" / "L1" / "x.partial"
    blocker.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        rerun_build(tmp_path)
    manifests = list((tmp_path / "processed").rglob("graph.json"))
    assert manifests == []
