"""Record each run: what it prints as it goes, and a record of the results.

Every script calls start_logging() first. Every script that writes results
also calls write_run_record() once at the end. The record says which code
made the results (the git commit, marked "-dirty" when files had been
changed since), with which options, from which input files (by their
SHA-256), with which versions of the main packages, on which platform,
and when. Writing a record never stops a run. The run record is the only
place that holds the date and time of a run: no logged line or TSV file
carries one.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

from defgraph.common.file_io import partial_path

# How current_commit marks code with changes that were not committed, and
# code whose commit git cannot tell.
DIRTY_MARK = "-dirty"
UNKNOWN_COMMIT = "unknown"

# The packages whose version can change a result.
RECORDED_PACKAGES = [
    "llvmlite",
    "networkx",
    "numba",
    "numpy",
    "ortools",
    "stanza",
    "sudachidict-full",
    "sudachipy",
    "torch",
]


def start_logging() -> None:
    """Send logging.info() lines to standard output, with nothing added.

    Standard output, not the usual standard error, so that "> file" keeps
    a script's report, as it did when the scripts printed it. Nothing is
    added to a line (no time), so a saved table is plain TSV.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def now() -> str:
    """Return the local time with its offset from UTC, to the second.

    Returns
    -------
    str
        For example "2026-10-01T20:15:00+09:00".
    """
    return datetime.now().astimezone().isoformat(timespec="seconds")


def current_commit(folder: Path) -> str:
    """Return the commit checked out in `folder`, marked if files changed.

    Parameters
    ----------
    folder
        Any folder inside the repository.

    Returns
    -------
    str
        The short commit hash, with "-dirty" added when a tracked file has
        been changed since, or "unknown" when git cannot tell.
    """
    try:
        commit = run_git(folder, ["rev-parse", "--short", "HEAD"])
        changes = run_git(folder, ["status", "--porcelain", "--untracked-files=no"])
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN_COMMIT
    if changes:
        return commit + DIRTY_MARK
    return commit


def run_git(folder: Path, arguments: list[str]) -> str:
    """Run git in `folder` and return what it prints, without spaces around.

    Parameters
    ----------
    folder
        The folder to run git in.
    arguments
        What follows "git" on the command line.

    Returns
    -------
    str
        The standard output of git.
    """
    result = subprocess.run(
        ["git", *arguments],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def package_versions() -> dict[str, str]:
    """Return the installed version of each recorded package.

    Returns
    -------
    dict[str, str]
        Package name -> version, or "not installed".
    """
    versions: dict[str, str] = {}
    for name in RECORDED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def describe_platform() -> dict[str, str]:
    """Return the system, the processor type and the C library of this machine.

    Python's math functions, such as math.exp, come from the C library, so
    their last bit can differ from one platform to another.

    Returns
    -------
    dict[str, str]
        "system" (sys.platform, such as "linux" or "win32"), "machine"
        (platform.machine(), such as "x86_64") and "libc" (the name and
        version platform.libc_ver() finds, empty where it finds none, as
        on Windows).
    """
    libc_name, libc_version = platform.libc_ver()
    return {
        "system": sys.platform,
        "machine": platform.machine(),
        "libc": f"{libc_name} {libc_version}".strip(),
    }


def get_run_record_path(out_dir: Path) -> Path:
    """Return where the running script keeps its run record in `out_dir`.

    Parameters
    ----------
    out_dir
        The folder that holds the results of this run.

    Returns
    -------
    Path
        out_dir/<script>.run.json, named after the script that is running
        without its step number: scripts/graphs/02_build_graph.py keeps its
        record in build_graph.run.json.
    """
    script = Path(sys.argv[0]).resolve()
    return out_dir / f"{remove_step_number(script.stem)}.run.json"


def remove_step_number(script_name: str) -> str:
    """Return the name of a script without the step number in front of it.

    A record is named after what its script does, not after the script's
    place in the order of the steps, so a later step can find the record
    of an earlier one by a fixed name (analysis_io.ANALYSIS_RUN_RECORD).

    Parameters
    ----------
    script_name
        The script's file name without ".py", such as "02_build_graph".

    Returns
    -------
    str
        The name after the digits and the "_" that follows them, such as
        "build_graph"; the name unchanged if it does not start with digits
        and a "_".
    """
    step_number, separator, rest = script_name.partition("_")
    if separator and step_number.isdecimal() and rest:
        return rest
    return script_name


def write_run_record(
    out_dir: Path,
    options: dict[str, object],
    started_at: str,
    input_sha256: dict[str, str] | None = None,
) -> Path:
    """Write <script>.run.json into `out_dir` and return its path.

    The file is named after the script that is running, so the records of
    several scripts that write into the same folder do not overwrite each
    other. It is written whole or not at all.

    Parameters
    ----------
    out_dir
        The folder that holds the results of this run.
    options
        Every command-line option of the run, by name.
    started_at
        When the run started, as given by now().
    input_sha256
        The SHA-256 of each input file, by its path, such as the five files
        of a graph that a later stage reads (docs/graph_format.md §3).
        They are kept under "inputs", sorted by path.

    Returns
    -------
    Path
        The path of the record written.
    """
    script = Path(sys.argv[0]).resolve()
    inputs = {}
    if input_sha256 is not None:
        for path in sorted(input_sha256):
            inputs[path] = input_sha256[path]
    option_texts = {}
    for name, value in sorted(options.items()):
        option_texts[name] = option_text(value)
    record = {
        "script": script.name,
        "commit": current_commit(script.parent),
        "options": option_texts,
        "inputs": inputs,
        "python": platform.python_version(),
        "platform": describe_platform(),
        "packages": package_versions(),
        "started_at": started_at,
        "finished_at": now(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = get_run_record_path(out_dir)
    text = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    partial_path(record_path).write_text(text, encoding="utf-8", newline="\n")
    partial_path(record_path).replace(record_path)
    return record_path


def option_text(value: object) -> str:
    """Write an option's value as text, a path with "/" on every system.

    Parameters
    ----------
    value
        The value of one command-line option.

    Returns
    -------
    str
        The value as text.
    """
    if isinstance(value, Path):
        return value.as_posix()
    return str(value)
