"""Write which mutual pairs of JWN PWN and Wiktionary keep.

scripts/comparison/09_compare_mutual_pairs.py writes into <results dir>/mutual_pairs/:

- jwn_pairs_kept.tsv: the JWN mutual pairs kept in PWN and in Wiktionary,
  the English nodes being those of wkt/pwn_shared/L1 (jwn_pairs.py). One
  row per place of jwn_pairs.JWN_PAIR_PLACES, in that order: all pairs,
  then those that make a component of two nodes alone, those in the JWN
  Core and those in another component. Columns: jwn_pair_place (the
  place), jwn_pair_count (the JWN mutual pairs there),
  pairs_with_candidates (those with a candidate pair),
  candidate_pair_total, mean_candidate_pair_count, pwn_kept_count,
  pwn_kept_share, wkt_kept_count, wkt_kept_share (the shares over
  pairs_with_candidates), both_count, pwn_only_count, wkt_only_count,
  share_difference (the PWN share minus the Wiktionary share),
  difference_lower_95 and difference_upper_95 (paired_test.py).

Shares and means have six decimals; a share or a difference over no pair
is written "undefined".
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from defgraph.common.file_io import write_tsv
from defgraph.comparison.comparison_io import format_value
from defgraph.mutual_pairs.jwn_pairs import KeptRow

STAGE = "mutual_pairs"
JWN_PAIRS_KEPT_FILE = "jwn_pairs_kept.tsv"
JWN_PAIRS_KEPT_HEADER = (
    "jwn_pair_place",
    "jwn_pair_count",
    "pairs_with_candidates",
    "candidate_pair_total",
    "mean_candidate_pair_count",
    "pwn_kept_count",
    "pwn_kept_share",
    "wkt_kept_count",
    "wkt_kept_share",
    "both_count",
    "pwn_only_count",
    "wkt_only_count",
    "share_difference",
    "difference_lower_95",
    "difference_upper_95",
)


def format_share(part: int, whole: int) -> str:
    """Write part / whole with six decimals, or "undefined" when whole is 0.

    Parameters
    ----------
    part
        The count of the part.
    whole
        The count of the whole.

    Returns
    -------
    str
        The share as text.
    """
    if whole == 0:
        return format_value(None)
    return format_value(part / whole)


def format_kept_row(place: str, row: KeptRow) -> list[str]:
    """Format one row of jwn_pairs_kept.tsv.

    Parameters
    ----------
    place
        Where the pairs lie in JWN (jwn_pairs.JWN_PAIR_PLACES).
    row
        The JWN mutual pairs there kept in PWN and in Wiktionary.

    Returns
    -------
    list[str]
        The values of JWN_PAIRS_KEPT_HEADER, as text.
    """
    counts = row.counts
    pwn_kept_count = counts.both_count + counts.pwn_only_count
    wkt_kept_count = counts.both_count + counts.wkt_only_count
    mean_text = format_value(None)
    if counts.pair_count > 0:
        mean_text = format_value(counts.candidate_pair_total / counts.pair_count)
    test_values = [format_value(None)] * 3
    if row.test is not None:
        test_values = [
            format_value(row.test.difference),
            format_value(row.test.lower),
            format_value(row.test.upper),
        ]
    return [
        place,
        str(row.jwn_pair_count),
        str(counts.pair_count),
        str(counts.candidate_pair_total),
        mean_text,
        str(pwn_kept_count),
        format_share(pwn_kept_count, counts.pair_count),
        str(wkt_kept_count),
        format_share(wkt_kept_count, counts.pair_count),
        str(counts.both_count),
        str(counts.pwn_only_count),
        str(counts.wkt_only_count),
        *test_values,
    ]


def write_jwn_pairs_kept(out_dir: Path, rows: Sequence[tuple[str, KeptRow]]) -> Path:
    """Write jwn_pairs_kept.tsv.

    Parameters
    ----------
    out_dir
        The mutual_pairs folder; it is made if missing.
    rows
        (place, the JWN mutual pairs there kept in PWN and in Wiktionary),
        in the order to write them.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / JWN_PAIRS_KEPT_FILE
    values = []
    for place, row in rows:
        values.append(format_kept_row(place, row))
    write_tsv(path, JWN_PAIRS_KEPT_HEADER, values)
    return path
