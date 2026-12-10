"""Analyze the segments of one dictionary and store one row per token.

Makes the segments of the dictionary: for PWN and JWN from wnjpn.db
(docs/preprocessing.md §2), only those of synsets that have a sense in
the dictionary; for Wiktionary from the wiktextract dump
(docs/wiktionary.md). It runs the analyzers on them (§3), and writes
segments.tsv, tokens.tsv, events.tsv,
for JWN the Sudachi configuration, and the run record into
<results dir>/build_graph/analysis/<dictionary>/.
The run record is deleted first and written last. It lists the SHA-256 of
every dictionary file, Stanza model and (for JWN) Sudachi file read.
scripts/graphs/02_build_graph.py (PWN, JWN) and
scripts/graphs/03_build_wiktionary_graphs.py (Wiktionary) then build the
graphs from the stored analysis.

The events of making the segments are not stored: build_graph makes the
segments again and counts them itself.

Example:
    uv run python scripts/graphs/01_analyze_definitions.py --dictionary jwn
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from defgraph.build_graph.analysis import (
    EnglishAnalyzer,
    JapaneseAnalyzer,
    list_sudachi_files,
    set_thread_count,
)
from defgraph.build_graph.analysis_io import (
    get_analysis_dir,
    list_stanza_files,
    write_analyzed_segments,
    write_events,
    write_sudachi_config,
    write_tokens,
)
from defgraph.build_graph.events import Event
from defgraph.build_graph.inputs_io import (
    compute_input_sha256,
    list_segment_files,
    read_segments,
)
from defgraph.build_graph.tokens import Token
from defgraph.build_graph.wiktionary import keep_wiktionary_senses
from defgraph.build_graph.wiktionary_io import (
    get_dump_path,
    read_english_entries,
)
from defgraph.common.file_io import compute_sha256
from defgraph.common.run_record import (
    get_run_record_path,
    now,
    start_logging,
    write_run_record,
)
from defgraph.graph.types import (
    DICTIONARIES,
    Dictionary,
    Segment,
    parse_wordnet,
)

# How many batches go by between two progress lines.
BATCHES_PER_PROGRESS_LINE = 20


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dictionary", required=True, choices=DICTIONARIES, help="jwn, pwn or wkt"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="the folder of the dictionaries (default: data/raw)",
    )
    parser.add_argument(
        "--stanza-dir",
        type=Path,
        default=Path("data/raw/stanza"),
        help="the folder of Stanza's models (default: data/raw/stanza)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/results"),
        help="the folder that holds the results of every stage (default: data/results)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="segments given to the analyzers at once (default: 256)",
    )
    parser.add_argument(
        "--thread-count",
        type=int,
        default=4,
        help="threads torch uses; the same count gives the same bytes (default: 4)",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="run Stanza on the GPU (CUDA); without it, on the CPU",
    )
    return parser.parse_args()


def analyze_segments(
    analyzer: JapaneseAnalyzer | EnglishAnalyzer,
    segments: tuple[Segment, ...],
    batch_size: int,
    events: list[Event],
) -> Iterator[Token]:
    """Analyze the segments batch by batch, logging the progress.

    The tokens are given out batch by batch, so that they can be written
    as they come: those of a whole dictionary may not fit in memory.

    Parameters
    ----------
    analyzer
        The dictionary's analyzer.
    segments
        The segments, sorted by synset and number.
    batch_size
        How many segments go to the analyzer at once.
    events
        The list the events of the analysis are added to.

    Yields
    ------
    Token
        The tokens in segment order and then by position.
    """
    batch_starts = range(0, len(segments), batch_size)
    for batch_number, batch_start in enumerate(batch_starts, start=1):
        batch = segments[batch_start : batch_start + batch_size]
        yield from analyzer.analyze(batch, events)
        if batch_number % BATCHES_PER_PROGRESS_LINE == 0:
            done_count = batch_start + len(batch)
            logging.info(f"analyzed\t{done_count}\tof\t{len(segments)}")


def read_dictionary_segments(
    raw_dir: Path, dictionary: Dictionary
) -> tuple[Segment, ...]:
    """Make the segments of a dictionary from its files.

    Parameters
    ----------
    raw_dir
        The folder of the dictionaries.
    dictionary
        "jwn", "pwn" or "wkt".

    Returns
    -------
    tuple[Segment, ...]
        The segments, sorted by synset and number.
    """
    if dictionary == "wkt":
        entries = read_english_entries(get_dump_path(raw_dir))
        return keep_wiktionary_senses(entries).segments
    segments, _segment_events = read_segments(raw_dir, parse_wordnet(dictionary))
    return segments


def list_input_sha256(args: argparse.Namespace) -> dict[str, str]:
    """Hash every file the analysis of the chosen dictionary reads.

    Parameters
    ----------
    args
        The command line.

    Returns
    -------
    dict[str, str]
        Path -> SHA-256: the dictionary files, the Stanza models, and for
        JWN Sudachi's configuration and dictionary (named by their place in
        the installed packages).
    """
    dictionary: Dictionary = args.dictionary
    if dictionary == "wkt":
        paths = [get_dump_path(args.raw_dir)]
    else:
        paths = list_segment_files(args.raw_dir, parse_wordnet(dictionary))
    paths.extend(list_stanza_files(args.stanza_dir, dictionary))
    sha256_by_path = compute_input_sha256(paths)
    if dictionary == "jwn":
        for name, path in list_sudachi_files().items():
            sha256_by_path[name] = compute_sha256(path)
    return sha256_by_path


def main() -> None:
    """Make, analyze and store the segments of one dictionary."""
    start_logging()
    started_at = now()
    args = parse_args()
    dictionary: Dictionary = args.dictionary
    # Hashed first, so that a missing model stops the run before the analysis.
    sha256_by_path = list_input_sha256(args)
    set_thread_count(args.thread_count)
    segments = read_dictionary_segments(args.raw_dir, dictionary)
    analyzer: JapaneseAnalyzer | EnglishAnalyzer
    if dictionary == "jwn":
        analyzer = JapaneseAnalyzer(args.stanza_dir, is_on_gpu=args.gpu)
    else:
        # Only PWN writes verb definitions that begin with the bare verb.
        analyzer = EnglishAnalyzer(
            args.stanza_dir, has_verb_hint=dictionary == "pwn", is_on_gpu=args.gpu
        )
    out_dir = get_analysis_dir(args.results_dir, dictionary)
    get_run_record_path(out_dir).unlink(missing_ok=True)
    write_analyzed_segments(out_dir, segments)
    events: list[Event] = []
    tokens = analyze_segments(analyzer, segments, args.batch_size, events)
    write_tokens(out_dir, tokens)
    write_events(out_dir, events)
    if isinstance(analyzer, JapaneseAnalyzer):
        write_sudachi_config(out_dir, analyzer.sudachi_config)
    write_run_record(out_dir, vars(args), started_at, sha256_by_path)

    logging.info(f"dictionary\t{dictionary}")
    logging.info(f"segment_count\t{len(segments)}")
    event_counts = Counter(event.name for event in events)
    for name in sorted(event_counts):
        logging.info(f"{name}\t{event_counts[name]}")


if __name__ == "__main__":
    main()
