"""A tiny wiktextract dump, its analysis written by hand, and a build.

The entries are made up for the tests, in the format of the wiktextract
dump. Their words meet the tiny PWN of tiny_dictionaries.py, whose graphs
tiny_analysis.run_build writes first:

| entry | part of speech | sense kept as | synset |
|---|---|---|---|
| animal | noun | A living thing. | 00000001-n |
| dog | noun | An animal that barks. | 00000002-n |
| dog | noun | A hot dog. (under "A food.") | 00000003-n |
| hot dog | noun | A sausage in a bun. | 00000004-n |
| puppy | noun | A young dog. | 00000005-n |
| bark | verb | To make the sound of a dog. | 00000006-v |
| dogs | noun | (form-of: dropped) | |
| of | prep | (part of speech: dropped) | |
| chien | French | (not English: not read) | |

The tokens carry the UD tags and heads that UD English EWT gives these
words; tests/test_build_wiktionary_graphs.py works out the graphs they give
by hand.
"""

import gzip
import hashlib
import json
import os
import subprocess
import sys

from defgraph.build_graph.analysis_io import (
    ANALYSIS_RUN_RECORD,
    get_analysis_dir,
    write_analyzed_segments,
    write_events,
    write_tokens,
)
from tiny_analysis import REPOSITORY, make_segments, make_tokens, run_build

WIKTIONARY_SCRIPT = REPOSITORY / "scripts" / "graphs" / "03_build_wiktionary_graphs.py"
DUMP_PATH = ("wkt", "raw-wiktextract-data.jsonl.gz")


def english(word, pos, *senses):
    return {
        "word": word,
        "lang": "English",
        "lang_code": "en",
        "pos": pos,
        "senses": list(senses),
    }


DUMP_RECORDS = (
    english(
        "dog",
        "noun",
        {"glosses": ["An animal that barks."]},
        {"glosses": ["A food.", "A hot dog."]},
    ),
    english(
        "dogs", "noun", {"glosses": ["plural of dog"], "tags": ["form-of", "plural"]}
    ),
    english("animal", "noun", {"glosses": ["A living thing."]}),
    english("bark", "verb", {"glosses": ["To make the sound of a dog."]}),
    english("hot dog", "noun", {"glosses": ["A sausage in a bun."]}),
    english("puppy", "noun", {"glosses": ["A young dog."]}),
    english("of", "prep", {"glosses": ["From."]}),
    {"word": "chien", "lang": "French", "lang_code": "fr", "pos": "noun", "senses": []},
)
SEGMENT_BY_SYNSET = {
    "00000001-n": "A living thing.",
    "00000002-n": "An animal that barks.",
    "00000003-n": "A hot dog.",
    "00000004-n": "A sausage in a bun.",
    "00000005-n": "A young dog.",
    "00000006-v": "To make the sound of a dog.",
}
# synset, surface, upos, xpos, head, relation, base form
TOKEN_ROWS = (
    ("00000001-n", "A", "DET", "DT", 2, "det", "a"),
    ("00000001-n", "living", "ADJ", "JJ", 2, "amod", "living"),
    ("00000001-n", "thing", "NOUN", "NN", None, "root", "thing"),
    ("00000001-n", ".", "PUNCT", ".", 2, "punct", "."),
    ("00000002-n", "An", "DET", "DT", 1, "det", "a"),
    ("00000002-n", "animal", "NOUN", "NN", None, "root", "animal"),
    ("00000002-n", "that", "PRON", "WDT", 3, "nsubj", "that"),
    ("00000002-n", "barks", "VERB", "VBZ", 1, "acl:relcl", "bark"),
    ("00000002-n", ".", "PUNCT", ".", 1, "punct", "."),
    ("00000003-n", "A", "DET", "DT", 2, "det", "a"),
    ("00000003-n", "hot", "ADJ", "JJ", 2, "amod", "hot"),
    ("00000003-n", "dog", "NOUN", "NN", None, "root", "dog"),
    ("00000003-n", ".", "PUNCT", ".", 2, "punct", "."),
    ("00000004-n", "A", "DET", "DT", 1, "det", "a"),
    ("00000004-n", "sausage", "NOUN", "NN", None, "root", "sausage"),
    ("00000004-n", "in", "ADP", "IN", 4, "case", "in"),
    ("00000004-n", "a", "DET", "DT", 4, "det", "a"),
    ("00000004-n", "bun", "NOUN", "NN", 1, "nmod", "bun"),
    ("00000004-n", ".", "PUNCT", ".", 1, "punct", "."),
    ("00000005-n", "A", "DET", "DT", 2, "det", "a"),
    ("00000005-n", "young", "ADJ", "JJ", 2, "amod", "young"),
    ("00000005-n", "dog", "NOUN", "NN", None, "root", "dog"),
    ("00000005-n", ".", "PUNCT", ".", 2, "punct", "."),
    ("00000006-v", "To", "PART", "TO", 1, "mark", "to"),
    ("00000006-v", "make", "VERB", "VB", None, "root", "make"),
    ("00000006-v", "the", "DET", "DT", 3, "det", "the"),
    ("00000006-v", "sound", "NOUN", "NN", 1, "obj", "sound"),
    ("00000006-v", "of", "ADP", "IN", 6, "case", "of"),
    ("00000006-v", "a", "DET", "DT", 6, "det", "a"),
    ("00000006-v", "dog", "NOUN", "NN", 3, "nmod", "dog"),
    ("00000006-v", ".", "PUNCT", ".", 1, "punct", "."),
)


def write_dump(raw_dir, records=DUMP_RECORDS):
    """Write the tiny dump as raw_dir/wkt/raw-wiktextract-data.jsonl.gz."""
    path = raw_dir.joinpath(*DUMP_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for record in records:
        lines.append(json.dumps(record) + "\n")
    # mtime=0 keeps the time out of the gzip header, so the same records give
    # the same bytes.
    path.write_bytes(gzip.compress("".join(lines).encode("utf-8"), mtime=0))
    return path


def write_wiktionary_analysis(results_dir, dump_path):
    """Store the hand-made analysis of the tiny dump, with its run record."""
    analysis_dir = get_analysis_dir(results_dir, "wkt")
    write_analyzed_segments(analysis_dir, make_segments(SEGMENT_BY_SYNSET))
    write_tokens(analysis_dir, make_tokens(TOKEN_ROWS, SEGMENT_BY_SYNSET))
    write_events(analysis_dir, [])
    dump_sha256 = hashlib.sha256(dump_path.read_bytes()).hexdigest()
    inputs = {dump_path.as_posix(): dump_sha256, "stanza/en/model.pt": "0" * 64}
    (analysis_dir / ANALYSIS_RUN_RECORD).write_text(
        json.dumps({"inputs": inputs}), encoding="utf-8"
    )


def run_wiktionary_build(folder, seed="0", *, check=True):
    """Build the tiny PWN graphs, then the Wiktionary graphs, under folder."""
    run_build(folder, seed)
    dump_path = write_dump(folder / "raw")
    write_wiktionary_analysis(folder / "results", dump_path)
    return rerun_wiktionary_build(folder, seed, check=check)


def rerun_wiktionary_build(folder, seed="0", *, check=True):
    """Run graphs/03_build_wiktionary_graphs.py on the inputs already under folder."""
    environment = dict(os.environ, PYTHONHASHSEED=seed)
    command = [
        sys.executable,
        str(WIKTIONARY_SCRIPT),
        "--raw-dir",
        str(folder / "raw"),
        "--results-dir",
        str(folder / "results"),
        "--processed-dir",
        str(folder / "processed"),
    ]
    return subprocess.run(
        command, capture_output=True, text=True, check=check, env=environment
    )
