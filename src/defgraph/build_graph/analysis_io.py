"""Write and read the stored analysis of a dictionary's segments.

It is described in docs/preprocessing.md §3.

The analysis is tokens.tsv, with one row per token, sorted by synset,
segment number and position, and events.tsv, with the events of the
analysis (verb hints, tokens left out, ...). Every graph is built from
them, so the analyzers run once per dictionary.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from defgraph.build_graph.events import Event
from defgraph.build_graph.tokens import Token
from defgraph.common.file_io import iterate_tsv, partial_path, read_tsv, write_tsv
from defgraph.graph.types import LANGUAGE_BY_DICTIONARY, Dictionary, Segment

STAGE = "build_graph"
ANALYSIS_FOLDER = "analysis"
TOKENS_FILE = "tokens.tsv"
TOKENS_HEADER = (
    "synset",
    "segment_index",
    "position",
    "start",
    "end",
    "surface",
    "base_form",
    "normalized_form",
    "upos",
    "xpos",
    "head",
    "relation",
    "is_split",
)
EVENTS_FILE = "events.tsv"
EVENTS_HEADER = ("synset", "segment_index", "name", "form", "lemma", "pos")
# The run record that scripts/graphs/01_analyze_definitions.py writes next to them.
ANALYSIS_RUN_RECORD = "analyze_definitions.run.json"
# The segments the analysis was made from, so that a build can check them.
SEGMENTS_FILE = "segments.tsv"
SEGMENTS_HEADER = ("synset", "segment_index", "segment")
# The Sudachi configuration the Japanese analysis ran with.
SUDACHI_CONFIG_FILE = "sudachi_config.json"
STANZA_RESOURCES_FILE = "resources.json"


def get_analysis_dir(results_dir: Path, dictionary: Dictionary) -> Path:
    """Return the folder of a dictionary's stored analysis.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    dictionary
        "jwn", "pwn" or "wkt".

    Returns
    -------
    Path
        results_dir/build_graph/analysis/<dictionary>.
    """
    return results_dir / STAGE / ANALYSIS_FOLDER / dictionary


def write_tokens(analysis_dir: Path, tokens: Iterable[Token]) -> Path:
    """Write tokens.tsv.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder. It is made if it is missing.
    tokens
        The tokens, sorted by synset, segment number and position.

    Returns
    -------
    Path
        The file written. Its columns are TOKENS_HEADER; head is empty for
        no head, and is_split is 1 or 0.
    """
    analysis_dir.mkdir(parents=True, exist_ok=True)
    path = analysis_dir / TOKENS_FILE
    write_tsv(path, TOKENS_HEADER, _make_token_rows(tokens))
    return path


def _make_token_rows(tokens: Iterable[Token]) -> Iterator[list[str]]:
    for token in tokens:
        yield [
            token.synset,
            str(token.segment_index),
            str(token.position),
            str(token.start),
            str(token.end),
            token.surface,
            token.base_form,
            token.normalized_form,
            token.upos,
            token.xpos,
            "" if token.head is None else str(token.head),
            token.relation,
            "1" if token.is_split else "0",
        ]


def read_tokens(analysis_dir: Path) -> tuple[Token, ...]:
    """Read tokens.tsv.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.

    Returns
    -------
    tuple[Token, ...]
        The tokens in file order.
    """
    return tuple(iterate_tokens(analysis_dir))


def iterate_tokens(analysis_dir: Path) -> Iterator[Token]:
    """Read tokens.tsv one token at a time, for an analysis too large to hold.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.

    Yields
    ------
    Token
        The tokens in file order.
    """
    for values in iterate_tsv(analysis_dir / TOKENS_FILE, TOKENS_HEADER):
        yield parse_token_row(values)


def parse_token_row(values: list[str]) -> Token:
    """Read one row of tokens.tsv.

    Parameters
    ----------
    values
        The row's values, as many as TOKENS_HEADER.

    Returns
    -------
    Token
        The token.
    """
    return Token(
        synset=values[0],
        segment_index=int(values[1]),
        position=int(values[2]),
        start=int(values[3]),
        end=int(values[4]),
        surface=values[5],
        base_form=values[6],
        normalized_form=values[7],
        upos=values[8],
        xpos=values[9],
        head=None if values[10] == "" else int(values[10]),
        relation=values[11],
        is_split=values[12] == "1",
    )


def get_event_sort_key(event: Event) -> tuple[str, int, str, str, str, str]:
    """Return the order of events in events.tsv.

    Parameters
    ----------
    event
        An event.

    Returns
    -------
    tuple[str, int, str, str, str, str]
        Its synset, segment number, name, form, lemma and part of speech.
    """
    return (
        event.synset,
        event.segment_index,
        event.name,
        event.form,
        event.lemma,
        event.pos,
    )


def write_events(folder: Path, events: Iterable[Event]) -> Path:
    """Write events.tsv.

    Parameters
    ----------
    folder
        The folder to write into. It is made if it is missing.
    events
        The events, in any order.

    Returns
    -------
    Path
        The file written: one row per event, with the columns EVENTS_HEADER,
        sorted by every column.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / EVENTS_FILE
    rows = []
    for event in sorted(events, key=get_event_sort_key):
        rows.append(
            [
                event.synset,
                str(event.segment_index),
                event.name,
                event.form,
                event.lemma,
                event.pos,
            ]
        )
    write_tsv(path, EVENTS_HEADER, rows)
    return path


def read_events(folder: Path) -> tuple[Event, ...]:
    """Read events.tsv.

    Parameters
    ----------
    folder
        The folder that holds it.

    Returns
    -------
    tuple[Event, ...]
        The events in file order.
    """
    events = []
    for values in read_tsv(folder / EVENTS_FILE, EVENTS_HEADER):
        events.append(
            Event(values[0], int(values[1]), values[2], values[3], values[4], values[5])
        )
    return tuple(events)


def write_analyzed_segments(analysis_dir: Path, segments: Iterable[Segment]) -> Path:
    """Write segments.tsv: the segments the analysis was made from.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder. It is made if it is missing.
    segments
        The segments, sorted by synset and number.

    Returns
    -------
    Path
        The file written, with the columns SEGMENTS_HEADER.
    """
    analysis_dir.mkdir(parents=True, exist_ok=True)
    path = analysis_dir / SEGMENTS_FILE
    rows = []
    for segment in segments:
        rows.append([segment.synset, str(segment.segment_index), segment.segment])
    write_tsv(path, SEGMENTS_HEADER, rows)
    return path


def read_analyzed_segments(analysis_dir: Path) -> tuple[Segment, ...]:
    """Read segments.tsv.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.

    Returns
    -------
    tuple[Segment, ...]
        The segments in file order.
    """
    segments = []
    for values in read_tsv(analysis_dir / SEGMENTS_FILE, SEGMENTS_HEADER):
        segments.append(Segment(values[0], int(values[1]), values[2]))
    return tuple(segments)


def write_sudachi_config(analysis_dir: Path, config_json: str) -> Path:
    """Write the Sudachi configuration the Japanese analysis ran with.

    Parameters
    ----------
    analysis_dir
        The JWN analysis folder. It is made if it is missing.
    config_json
        The configuration as JSON, as Sudachi writes it.

    Returns
    -------
    Path
        The file written: the JSON and a line feed.
    """
    analysis_dir.mkdir(parents=True, exist_ok=True)
    path = analysis_dir / SUDACHI_CONFIG_FILE
    partial_path(path).write_text(config_json + "\n", encoding="utf-8", newline="\n")
    partial_path(path).replace(path)
    return path


def list_analysis_files(analysis_dir: Path, dictionary: Dictionary) -> list[Path]:
    """List the files of a stored analysis that a graph build depends on.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.
    dictionary
        "jwn", "pwn" or "wkt".

    Returns
    -------
    list[Path]
        tokens.tsv, events.tsv, segments.tsv and the analysis run record
        (which names the commit, the options such as the torch thread count,
        and the package versions), and for Japanese the Sudachi
        configuration.
    """
    names = [TOKENS_FILE, EVENTS_FILE, SEGMENTS_FILE, ANALYSIS_RUN_RECORD]
    if LANGUAGE_BY_DICTIONARY[dictionary] == "ja":
        names.append(SUDACHI_CONFIG_FILE)
    paths = []
    for name in names:
        paths.append(analysis_dir / name)
    return paths


def read_analysis_inputs(analysis_dir: Path) -> dict[str, str]:
    """Read the inputs listed in the run record of a stored analysis.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.

    Returns
    -------
    dict[str, str]
        Path -> SHA-256 of each file the analysis read: the dictionary
        files, the Stanza models and, for JWN, Sudachi's configuration and
        dictionary.

    Raises
    ------
    ValueError
        If the run record has no inputs.
    """
    path = analysis_dir / ANALYSIS_RUN_RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    inputs = record.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        message = f"{path}: no inputs"
        raise ValueError(message)
    sha256_by_path = {}
    for name, sha256 in inputs.items():
        sha256_by_path[str(name)] = str(sha256)
    return sha256_by_path


def list_stanza_files(stanza_dir: Path, dictionary: Dictionary) -> list[Path]:
    """List Stanza's resource list and every model file of a dictionary's language.

    Parameters
    ----------
    stanza_dir
        The folder of Stanza's models (data/raw/stanza).
    dictionary
        "jwn" (the ja models), "pwn" or "wkt" (the en models).

    Returns
    -------
    list[Path]
        resources.json, then the files under the language's folder, sorted.

    Raises
    ------
    ValueError
        If the language's folder holds no file.
    """
    # Stanza keeps the models of a language in a folder named by the
    # same code as LANGUAGE_BY_DICTIONARY gives.
    language_dir = stanza_dir / LANGUAGE_BY_DICTIONARY[dictionary]
    model_paths = []
    for path in language_dir.rglob("*"):
        if path.is_file():
            model_paths.append(path)
    if not model_paths:
        message = f"{language_dir}: no Stanza model"
        raise ValueError(message)
    model_paths.sort()
    return [stanza_dir / STANZA_RESOURCES_FILE, *model_paths]


def read_checked_analysis(
    analysis_dir: Path, segments: tuple[Segment, ...]
) -> tuple[tuple[Token, ...], tuple[Event, ...]]:
    """Read a stored analysis after checking it was made from these segments.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.
    segments
        The segments the build has just made from the dictionary files.

    Returns
    -------
    tuple[tuple[Token, ...], tuple[Event, ...]]
        The stored tokens and analysis events. An analysis made from other
        segments stops the run (check_analyzed_segments).
    """
    check_analyzed_segments(analysis_dir, segments)
    return read_tokens(analysis_dir), read_events(analysis_dir)


def check_analyzed_segments(analysis_dir: Path, segments: tuple[Segment, ...]) -> None:
    """Stop if a stored analysis was made from other segments.

    Parameters
    ----------
    analysis_dir
        The dictionary's analysis folder.
    segments
        The segments the build has just made from the dictionary files.

    Raises
    ------
    ValueError
        If the analysis was made from other segments.
    """
    if read_analyzed_segments(analysis_dir) != segments:
        message = f"{analysis_dir} was made from other segments; analyze them again"
        raise ValueError(message)
