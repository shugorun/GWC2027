"""A stored analysis of the tiny dictionaries, written by hand, and a build.

The tokens carry the UD tags and heads that UD English EWT and UD Japanese
GSD give these words; tests/test_build_graph_scripts.py works out the edges
and counts they give by hand.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from defgraph.build_graph.analysis_io import (
    ANALYSIS_RUN_RECORD,
    get_analysis_dir,
    write_analyzed_segments,
    write_events,
    write_sudachi_config,
    write_tokens,
)
from defgraph.build_graph.events import Event
from defgraph.build_graph.tokens import Token
from defgraph.graph.types import Segment
from tiny_dictionaries import JWN_SENSES, PWN_SYNSETS, write_raw_dir

REPOSITORY = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPOSITORY / "scripts" / "graphs" / "02_build_graph.py"

NOUN = "名詞,普通名詞,一般,*,*,*"
# synset, surface, upos, xpos, head, relation, base form
PWN_TOKEN_ROWS = (
    ("00000001-n", "an", "DET", "DT", 1, "det", "a"),
    ("00000001-n", "animal", "NOUN", "NN", None, "root", "animal"),
    ("00000001-n", "that", "PRON", "WDT", 3, "nsubj", "that"),
    ("00000001-n", "barks", "VERB", "VBZ", 1, "acl:relcl", "bark"),
    ("00000002-n", "a", "DET", "DT", 2, "det", "a"),
    ("00000002-n", "hot", "ADJ", "JJ", 2, "amod", "hot"),
    ("00000002-n", "dog", "NOUN", "NN", None, "root", "dog"),
    ("00000002-n", "or", "CCONJ", "CC", 5, "cc", "or"),
    ("00000002-n", "a", "DET", "DT", 5, "det", "a"),
    ("00000002-n", "dog", "NOUN", "NN", 2, "conj", "dog"),
    ("00000003-v", "make", "VERB", "VB", None, "root", "make"),
    ("00000003-v", "the", "DET", "DT", 2, "det", "the"),
    ("00000003-v", "sound", "NOUN", "NN", 0, "obj", "sound"),
    ("00000003-v", "of", "ADP", "IN", 5, "case", "of"),
    ("00000003-v", "a", "DET", "DT", 5, "det", "a"),
    ("00000003-v", "dog", "NOUN", "NN", 2, "nmod", "dog"),
    ("00000004-n", "a", "DET", "DT", 1, "det", "a"),
    ("00000004-n", "sausage", "NOUN", "NN", None, "root", "sausage"),
    ("00000005-a", "warm", "ADJ", "JJ", None, "root", "warm"),
)
JWN_TOKEN_ROWS = (
    (
        "00000001-n",
        "吠える",
        "VERB",
        "動詞,一般,*,*,下一段-ア行,連体形-一般",
        1,
        "acl",
        "吠える",
    ),
    ("00000001-n", "動物", "NOUN", NOUN, None, "root", "動物"),
    ("00000002-n", "生き物", "NOUN", NOUN, None, "root", "生き物"),
    ("00000003-v", "音", "NOUN", NOUN, 2, "obj", "音"),
    ("00000003-v", "を", "ADP", "助詞,格助詞,*,*,*,*", 0, "case", "を"),
    (
        "00000003-v",
        "出す",
        "VERB",
        "動詞,一般,*,*,五段-サ行,終止形-一般",
        None,
        "root",
        "出す",
    ),
)


def make_tokens(rows, segment_by_synset):
    """Make the stored tokens of each segment (all numbered 0) from rows."""
    tokens = []
    position = 0
    start = 0
    previous_synset = None
    for synset, surface, upos, xpos, head, relation, base_form in rows:
        if synset != previous_synset:
            position = 0
            start = 0
            previous_synset = synset
        start = segment_by_synset[synset].index(surface, start)
        token = Token(
            synset=synset,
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
        position += 1
        start += len(surface)
    return tokens


def make_segments(segment_by_synset):
    """Make the segments (all numbered 0) of the synsets, sorted."""
    segments = []
    for synset in sorted(segment_by_synset):
        segments.append(Segment(synset, 0, segment_by_synset[synset]))
    return segments


def write_analysis(results_dir, raw_dir):
    """Store the hand-made analysis of both dictionaries, with run records."""
    pwn_segments = {f"{o}-{p}": segment for o, p, _h, _g, segment in PWN_SYNSETS}
    jwn_segments = {synset: segment for _h, _p, synset, _s, segment in JWN_SENSES}
    database = raw_dir / "jwn" / "wnjpn.db"
    database_sha256 = hashlib.sha256(database.read_bytes()).hexdigest()
    analyses = {
        "jwn": (make_tokens(JWN_TOKEN_ROWS, jwn_segments), []),
        "pwn": (
            make_tokens(PWN_TOKEN_ROWS, pwn_segments),
            [Event("00000003-v", 0, "verb hints")],
        ),
    }
    segments_by_dictionary = {
        "jwn": make_segments(jwn_segments),
        "pwn": make_segments(pwn_segments),
    }
    for dictionary, (tokens, events) in analyses.items():
        analysis_dir = get_analysis_dir(results_dir, dictionary)
        write_analyzed_segments(analysis_dir, segments_by_dictionary[dictionary])
        write_tokens(analysis_dir, tokens)
        write_events(analysis_dir, events)
        if dictionary == "jwn":
            write_sudachi_config(analysis_dir, "{}")
        inputs = {
            database.as_posix(): database_sha256,
            f"stanza/{dictionary}/model.pt": "0" * 64,
        }
        record = {"inputs": inputs}
        (analysis_dir / ANALYSIS_RUN_RECORD).write_text(
            json.dumps(record), encoding="utf-8"
        )


def run_build(folder, seed="0"):
    """Write the tiny inputs under folder and run graphs/02_build_graph.py on them."""
    raw_dir = folder / "raw"
    results_dir = folder / "results"
    write_raw_dir(raw_dir)
    write_analysis(results_dir, raw_dir)
    environment = dict(os.environ, PYTHONHASHSEED=seed)
    command = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--raw-dir",
        str(raw_dir),
        "--results-dir",
        str(results_dir),
        "--processed-dir",
        str(folder / "processed"),
    ]
    return subprocess.run(
        command, capture_output=True, text=True, check=True, env=environment
    )
