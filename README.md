# Grounding Structure across Wordnets and Dictionaries

Code for the paper *A Preservation Index for Comparing Grounding Structure
across Wordnets and Dictionaries* by Shugo Kawasaki and Kanako Komiya, in
the Proceedings of the 14th Global Wordnet Conference (GWC 2027,
Amsterdam).

The code builds the dictionary graphs of the Princeton WordNet 3.0 (PWN),
the Japanese WordNet 1.1 (JWN) and the English Wiktionary, estimates the
grounding probability of every word, and compares the dictionaries with
the preservation index.

## Setup

[uv](https://docs.astral.sh/uv/) is needed; it installs Python 3.13.4,
the version `.python-version` pins, when the machine lacks it.

```
uv sync --locked
```

This makes `.venv` with the exact package versions in `uv.lock` and
installs this package (`defgraph`) into it. The dictionaries and the
analyzer models are not part of this repository: download them into
`data/raw/` as [docs/data_sources.md](docs/data_sources.md) describes,
which also gives the version, license and checksum of every file.

## Contents

| Paper | Code | Description |
|---|---|---|
| Sections 3.1 and 5.1, Appendix F | `scripts/graphs/01_analyze_definitions.py`, `scripts/graphs/02_build_graph.py`, `scripts/graphs/03_build_wiktionary_graphs.py` | The dictionary graphs: [docs/preprocessing.md](docs/preprocessing.md), [docs/wiktionary.md](docs/wiktionary.md), and their files, [docs/graph_format.md](docs/graph_format.md) |
| Section 3.1, Table 2 | `scripts/graphs/04_find_kernel_and_core.py` | The strongly connected components and the largest one: [docs/kernel_and_core.md](docs/kernel_and_core.md) |
| Sections 3.2 and 5.3, Appendix A, Table 2 | `scripts/grounding/01_estimate_grounding_shares.py`, `scripts/grounding/02_summarize_grounding_run.py` | The grounding probabilities: [docs/grounding.md](docs/grounding.md) |
| Appendix B, Table 6 | `scripts/grounding/03_validate_grounding_shares.py` | The comparison with minimum grounding sets on sampled subgraphs: [docs/grounding.md](docs/grounding.md) |
| Sections 4, 5.2, 5.4 and 6, Table 3 | `scripts/comparison/01_compare_languages.py`, `scripts/comparison/02_compare_with_itself.py`, `scripts/comparison/03_normalize_comparisons.py`, `scripts/comparison/04_compare_differences.py` | The preservation index and the comparisons of the dictionaries: [docs/comparison.md](docs/comparison.md) |
| Section 7, Tables 4 and 5 | `scripts/comparison/04_compare_differences.py`, `scripts/comparison/07_measure_source_swap.py`, `scripts/comparison/09_compare_mutual_pairs.py` | Where the agreement comes from: [docs/comparison.md](docs/comparison.md) |
| Appendices C to E, Tables 7 and 8 | `scripts/comparison/03_normalize_comparisons.py`, `scripts/comparison/05_check_sense_range.py`, `scripts/comparison/06_check_english_nodes.py`, `scripts/comparison/08_describe_comparison_cells.py` | Groups, contributions, the check of the normalization and the other analysis settings: [docs/comparison.md](docs/comparison.md) |

Every script explains its options with `--help`. The scripts write the
graphs under `data/processed/` and every result under `data/results/`.
The code is in `src/defgraph/`, and the tests are in `tests/`.

## Data

The files that the scripts made for the paper are published on Zenodo,
https://doi.org/10.5281/zenodo.25041774, under CC BY-SA 4.0; the parts
derived from PWN and JWN also stay under their own licenses.

| Archive | Contents |
|---|---|
| `graphs.zip` | Every graph that the preprocessing builds, under `data/processed/<dictionary>/<sense selection>/<L0 or L1>/`: the four of the paper (`pwn/shared/L1`, `pwn/all/L1`, `jwn/all/L1` and `wkt/pwn_shared/L1`) and the twelve others of [docs/preprocessing.md](docs/preprocessing.md) and [docs/wiktionary.md](docs/wiktionary.md). Each holds its headwords, edges, senses, definitions and the mentions that make each edge, and the counts of its preprocessing are under `data/results/build_graph/<graph>/`; `data/results/build_graph/wkt/titles.tsv` names the Wiktionary page of every Wiktionary sense |
| `analysis.zip` | The analysis of every definition of PWN, JWN and Wiktionary: its tokens, with their base forms, tags, heads and relations. With it, `scripts/graphs/02_build_graph.py` and `scripts/graphs/03_build_wiktionary_graphs.py` build the graphs without running the analyzers, but they still read the dictionaries in `data/raw/`; for Wiktionary that is the dump of 2026-09-02, which kaikki.org no longer offers |
| `results.zip` | The Kernel, the Core and the strongly connected components of every graph, the grounding probability of every headword of the four graphs of the paper, the comparison with minimum grounding sets, and the comparisons of the dictionaries |
| `grounding_snapshots.zip` | The grounding sets drawn in the largest strongly connected component of each of the four graphs of the paper, which the comparisons read |

Unzipped at the root of a checkout, each archive puts its files under
`data/`, where the scripts read them, with its license notices in
`data/LICENSE.md` and `data/licenses/`. A step can then be run on the
files of the steps before it without running them.

## Reproducing the results

The scripts run folder by folder, `graphs`, `grounding` and then
`comparison`, and by their numbers within each folder, since each reads
what the ones before it write. The commands and options of every run
behind the paper are listed at the end of [docs/grounding.md](docs/grounding.md)
and [docs/comparison.md](docs/comparison.md); every random generator is
seeded from the main seed 326616542. On a desktop computer the analysis of
the definitions of PWN and JWN took about an hour and a half, that of
Wiktionary two hours on a GPU ([docs/wiktionary.md](docs/wiktionary.md)
§6), the grounding probabilities about seven hours with the chains run in
parallel, and the comparisons about six hours. kaikki.org replaces its
Wiktionary dump about once a week, so the dump of 2026-09-02 that the
Wiktionary graphs were built from is no longer offered there; `graphs.zip`
holds all six Wiktionary graphs.

Next to its results, each script writes `<script>.run.json`, named
without the step number (`02_build_graph.py` writes `build_graph.run.json`):
the commit, every option, the package versions and the SHA-256 of every
input file.
The outputs are UTF-8 TSV files with sorted rows, so the same input gives
the same bytes.

## Terms

The code uses its own names for some terms of the paper.

| Paper | Code |
|---|---|
| dictionary graph | definition graph |
| word | headword, node (`Node(lemma, pos)`) |
| PWN<sub>shared</sub>, PWN<sub>all</sub>, JWN, Wiktionary | `pwn/shared/L1`, `pwn/all/L1`, `jwn/all/L1`, `wkt/pwn_shared/L1` |
| largest strongly connected component | Core |
| minimization of a grounding set | random-order pruning |
| λ | size penalty |
| grounding probability g | grounding share; the paper's is the penalized random-order share at size penalty 8 (`penalty_8`) |
| counterparts T(v) | translations |
| t(v) | translation share |
| groups | shuffle cells |
| unnormalized preservation index P | preservation index (`preservation_index`) |
| preservation index P̃ | normalized preservation index (`normalized_preservation_index`) |
| P<sub>self</sub> | self comparison |

## Checks

```
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

The tests marked `needs_data` read `data/raw/` and are skipped where it
is missing.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The
dictionaries and models have their own licenses
([docs/data_sources.md](docs/data_sources.md)) and are not redistributed
here.
