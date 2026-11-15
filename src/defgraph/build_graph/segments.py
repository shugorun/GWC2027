"""Make the segments of each synset from the synset_def rows.

Each row becomes one segment, numbered by its sid, after two text fixes:
whitespace at both ends is stripped, and the XML character entities that
NICT left in some rows are restored. For PWN, one of the two English rows
numbered 0 holds the whole gloss; it is left out (docs/preprocessing.md
§2).
"""

from __future__ import annotations

from collections.abc import Iterable

from defgraph.build_graph.events import (
    ENTITIES_RESTORED,
    NINE_ROWS_NOT_IN_GLOSS,
    ROWS_STRIPPED,
    SEGMENTS_LOST,
    SYNSETS_CUT,
    Event,
)
from defgraph.build_graph.jwn_db import DefinitionRow
from defgraph.graph.types import Segment, get_segment_sort_key

# The only entities in wnjpn.db's rows, with the characters they stand for.
XML_ENTITIES = (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"))
# wnjpn.db keeps at most this many segments of a synset (sid 0 to 8).
MAX_ROWS_PER_SYNSET = 9
USAGE_EXAMPLE_START = '"'


def fix_text(row: DefinitionRow, events: list[Event]) -> str:
    """Strip whitespace at both ends of a row and restore its XML entities.

    Parameters
    ----------
    row
        A row as stored.
    events
        Events to add to: "rows stripped" and "rows with entities restored".

    Returns
    -------
    str
        The fixed text.
    """
    stripped = row.text.strip()
    if stripped != row.text:
        events.append(Event(row.synset, row.sid, ROWS_STRIPPED))
    restored = stripped
    for entity, character in XML_ENTITIES:
        restored = restored.replace(entity, character)
    if restored != stripped:
        events.append(Event(row.synset, row.sid, ENTITIES_RESTORED))
    return restored


def group_rows_by_synset(
    rows: Iterable[DefinitionRow],
) -> dict[str, list[DefinitionRow]]:
    """Group rows by synset, each group in table order.

    Parameters
    ----------
    rows
        Rows in table order.

    Returns
    -------
    dict[str, list[DefinitionRow]]
        Synset name -> its rows, in the order they came.
    """
    groups: dict[str, list[DefinitionRow]] = {}
    for row in rows:
        groups.setdefault(row.synset, []).append(row)
    return groups


def leave_out_whole_gloss(rows: list[DefinitionRow], gloss: str) -> list[DefinitionRow]:
    """Return a synset's English rows without the first sid-0 row equal to the gloss.

    Parameters
    ----------
    rows
        The synset's English rows in table order.
    gloss
        The synset's WNDB gloss, stripped.

    Returns
    -------
    list[DefinitionRow]
        The other rows, in table order.

    Raises
    ------
    ValueError
        If no row numbered 0 equals the gloss once stripped.
    """
    for index, row in enumerate(rows):
        if row.sid == 0 and row.text.strip() == gloss:
            return rows[:index] + rows[index + 1 :]
    message = f"{rows[0].synset}: no row numbered 0 holds the whole gloss"
    raise ValueError(message)


def make_synset_segments(
    rows: list[DefinitionRow], events: list[Event]
) -> list[Segment]:
    """Make one synset's segments from its rows.

    Parameters
    ----------
    rows
        The synset's segment rows (for PWN, without the whole-gloss row).
    events
        Events to add to (see fix_text).

    Returns
    -------
    list[Segment]
        One segment per row, numbered by its sid, sorted by number.

    Raises
    ------
    ValueError
        If two rows have the same sid.
    """
    segments = []
    numbers = set()
    for row in rows:
        if row.sid in numbers:
            message = f"{row.synset}: two rows numbered {row.sid}"
            raise ValueError(message)
        numbers.add(row.sid)
        segments.append(Segment(row.synset, row.sid, fix_text(row, events)))
    segments.sort(key=get_segment_sort_key)
    return segments


def count_lost_segments(
    segments: list[Segment], gloss: str, events: list[Event]
) -> None:
    """Record the parts of a gloss cut off by the nine-row limit of wnjpn.db.

    A synset with nine segments loses the ";"-separated parts of its gloss
    that follow the ninth segment's text and are not usage examples. The
    events go to the ninth segment.

    Parameters
    ----------
    segments
        One synset's PWN segments, sorted by number.
    gloss
        The synset's WNDB gloss, stripped.
    events
        Events to add to: "synsets cut at nine segments", one "segments
        lost to the nine-row limit" per part lost, or "nine-segment
        synsets not found in the gloss" when the ninth segment's text is
        not in the gloss.
    """
    if len(segments) < MAX_ROWS_PER_SYNSET:
        return
    last = segments[-1]
    place = gloss.find(last.segment)
    if place < 0:
        events.append(
            Event(
                last.synset,
                last.segment_index,
                NINE_ROWS_NOT_IN_GLOSS,
            )
        )
        return
    lost = []
    for part in gloss[place + len(last.segment) :].split(";"):
        part = part.strip()
        if part and not part.startswith(USAGE_EXAMPLE_START):
            lost.append(
                Event(
                    last.synset,
                    last.segment_index,
                    SEGMENTS_LOST,
                )
            )
    if lost:
        events.append(Event(last.synset, last.segment_index, SYNSETS_CUT))
        events.extend(lost)


def make_pwn_segments(
    rows: Iterable[DefinitionRow], glosses: dict[str, str]
) -> tuple[tuple[Segment, ...], list[Event]]:
    """Make the segments of every PWN synset.

    Parameters
    ----------
    rows
        Every English synset_def row, in table order.
    glosses
        Synset name -> its WNDB gloss, stripped.

    Returns
    -------
    tuple[tuple[Segment, ...], list[Event]]
        The segments sorted by synset and number, and the events of the
        text fixes and of the nine-row limit.
    """
    events: list[Event] = []
    segments: list[Segment] = []
    for synset, synset_rows in group_rows_by_synset(rows).items():
        gloss = glosses[synset]
        kept_rows = leave_out_whole_gloss(synset_rows, gloss)
        synset_segments = make_synset_segments(kept_rows, events)
        count_lost_segments(synset_segments, gloss, events)
        segments.extend(synset_segments)
    segments.sort(key=get_segment_sort_key)
    return tuple(segments), events


def make_jwn_segments(
    rows: Iterable[DefinitionRow],
) -> tuple[tuple[Segment, ...], list[Event]]:
    """Make the segments of every JWN synset.

    Parameters
    ----------
    rows
        Every Japanese synset_def row, in table order.

    Returns
    -------
    tuple[tuple[Segment, ...], list[Event]]
        The segments sorted by synset and number, and the events of the
        text fixes.
    """
    events: list[Event] = []
    segments: list[Segment] = []
    for synset_rows in group_rows_by_synset(rows).values():
        segments.extend(make_synset_segments(synset_rows, events))
    segments.sort(key=get_segment_sort_key)
    return tuple(segments), events
