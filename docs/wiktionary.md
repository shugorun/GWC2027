# Wiktionary preprocessing

This file says how the six Wiktionary graphs of
[the graph format](graph_format.md) §5 are made from the English
Wiktionary: which senses are kept, how their lemmas and definitions are
written, and how their mentions are found (paper Section 5.1). The graphs
serve to compare an English dictionary written independently of PWN with
`pwn/all` and `pwn/shared`; the paper uses `wkt/pwn_shared/L1`.

Two scripts make them:

```
uv run python scripts/graphs/01_analyze_definitions.py --dictionary wkt
uv run python scripts/graphs/03_build_wiktionary_graphs.py
```

The first stores the analysis of every segment
(`data/results/build_graph/analysis/wkt/`); the second reads it, builds
and checks the six graphs and writes them under `data/processed/wkt/`.
It reads the PWN graphs `pwn/all` and `pwn/shared` from
`data/processed/`, so `scripts/graphs/02_build_graph.py` runs first.

## 1. Source

The raw data of [Wiktextract](https://github.com/tatuylonen/wiktextract)
for the English edition of Wiktionary, from
https://kaikki.org/dictionary/rawdata.html, kept compressed as
`data/raw/wkt/raw-wiktextract-data.jsonl.gz` (one JSON object per line;
its version and checksum are in [data_sources.md](data_sources.md)). The
file is read as it is, compressed. Only the entries of English words
(`lang_code` "en") are read; an entry is one title with one part of
speech.

## 2. Senses kept

A sense of an entry is kept when all of these hold; each sense dropped is
counted by its reason.

1. Its entry's part of speech is one PWN has:

   | Wiktionary (`pos`) | Part of speech |
   |---|---|
   | `noun`, `name` (proper noun) | `n` |
   | `verb` | `v` |
   | `adj` | `a` |
   | `adv` | `r` |

   PWN also lists proper nouns as nouns. The senses of every other part of
   speech (phrase, preposition, pronoun, conjunction, interjection, affix,
   symbol, ...) are counted by that part of speech.
2. It is no form-of sense ("plural of dog") and no alt-of sense
   ("Alternative form of color"): one with the tag `form-of` (`alt-of`) or
   the list `form_of` (`alt_of`) of the words it points to. These senses
   note an inflection or a spelling rather than define a meaning, and
   would add many edges to the headwords they point to.
3. It has a definition: Wiktextract's `glosses` are not empty. For a sense
   under another sense, the definitions of the senses above it come first;
   the sense's own definition, the last, is the one kept.
4. Its title can be written as a lemma (§3).

A sense that fails several of these is counted once, under the first
reason in this order: part of speech, title, form-of, alt-of, no
definition.

## 3. Lemmas

The lemma of a sense is its entry's title spelled as PWN spells lemmas,
by `make_pwn_style_lemma` (graph format §2): lowercased, without the
combining marks of its canonical decomposition, and with `_` for each
space (`Hot dog` becomes `hot_dog`, `café` becomes `cafe`). Titles that
become the same lemma (`US` and `us`) give one headword, which holds the
senses of both; each title beyond the first of a headword is counted. A
title whose lemma breaks the graph format (a tab, say) is dropped with
its senses and counted.

## 4. Definitions and segments

Each sense kept has one segment, numbered 0: its definition. The graph
format forbids some characters in any value, so the definition is changed
in three ways only, each counted (one count per definition changed):

- every double quote is dropped (`Used to say "yes".` becomes
  `Used to say yes.`);
- every other forbidden character (a tab, a line break, another control
  character) becomes a space;
- whitespace at both ends is stripped.

A definition left empty drops its sense, counted as one without a
definition; each change made to it is counted too.

## 5. Synsets

Wiktionary has no synsets, so each sense kept gets one of its own
(graph format §1). The senses are sorted by part of speech, lemma and
dump order and numbered from 1; the k-th is named `<k>-<pos>`, with k
written as eight digits (`00000042-n`).

Beside its synset, each sense keeps the page title of its entry in
`data/results/build_graph/wkt/titles.tsv`. A lemma is lowercased and
loses its accents (`Paris` and `paris` are two pages but one lemma), so
only the page title names the page the definition comes from,
`https://en.wiktionary.org/wiki/<page title>` with `_` for each space and
percent-encoded as in the path of a URL (`?` as `%3F`, `%` as `%25`).
The history of that page lists the authors of the definition, whom the
license of Wiktionary (CC BY-SA) asks a reuser to credit. The page title
is the entry's title, except for a title that Wiktionary cannot use as
the name of a page: that page lies under `Unsupported titles/`, and the
dump gives its name as `original_title` (the entry `` C`num` ``, for C#,
is on `` Unsupported titles/C`num` ``).

## 6. Analysis and mentions

The definitions are English, so they are analyzed and matched exactly as
PWN's are (docs/preprocessing.md §3 to §6), with the English rules
(`LANGUAGE_BY_DICTIONARY`): the same Stanza models, content tokens, fixed
expressions, keys, morphy with PWN's exception lists, L0 and L1. Only the
headwords looked up are Wiktionary's own (those of `wkt/all`). Two things
differ, both because of the text:

- No verb hint. Wiktionary's verb definitions already begin with "To"
  ("To make a sound."), which Stanza reads as the infinitive marker.
- Keys are spelled as lemmas are (lowercased, without accents), so
  `café` in a definition reaches the headword cafe. PWN's definitions hold
  no accented letter, so this changes nothing for PWN.

Stanza gives a few words a lemma that tokens.tsv cannot hold (the double
prime ″, for one, gets a double quote as its lemma); such a word
takes its surface as its base form, counted ("words whose Stanza lemma
holds a tab, a line break or a double quote (surface used)"). PWN's
analysis has none.

The analysis ran on a GPU, which the locked environment cannot use (its
torch is the CPU build): an NVIDIA GeForce RTX 4090 (driver 580.159.04)
rented on RunPod, under Ubuntu 22.04, with

```
uv export --frozen --no-dev --no-hashes --no-emit-project -o req.txt
grep -vE '^torch==' req.txt > req-no-torch.txt
uv venv venv --python 3.13
uv pip install --python venv "torch==2.14.0+cu126" \
    --index-url https://download.pytorch.org/whl/cu126 \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match -c req-no-torch.txt
uv pip install --python venv -r req-no-torch.txt
uv pip install --python venv --no-deps -e .
venv/bin/python scripts/graphs/01_analyze_definitions.py --dictionary wkt \
    --gpu --batch-size 500
```

So every package is the locked one but torch, which is the same version
built for CUDA 12.6. A GPU does not give quite the CPU's tokens: on a
local RTX 3060 Ti, 2,048 PWN segments got 4 of 16,229 tokens with another
tag or head (close calls between two readings), though the same GPU gave
the same bytes when the analysis ran again. The GPU model changes a few
such tokens too, while the driver did not: on the first 71,983 Wiktionary
segments (591,293 tokens), another RTX 4090 with driver 570.172.08 gave
the same bytes, and the RTX 3060 Ti at the same batch size gave 22 tokens
another head, relation, tag or base form, and the same boundaries for
all. (The batch size is 500 because batches of 2000 filled the RTX 3060
Ti's 8 GB.)

## 7. Graphs and counts

`wkt/all` holds every sense kept. `wkt/pwn_all` and `wkt/pwn_shared` hold
every sense of `wkt/all` whose headword is a node of `pwn/all` or of
`pwn/shared` respectively, with the same multi-token matching; their
segments and mentions follow from `wkt/all` (graph format §1). All six
graphs are checked (`check_wiktionary_graphs`: graph-1 to graph-7,
across-1 to across-4 and across-8) before any is written.

The counts and the titles go to `data/results/build_graph/`:

- `wkt/<sense selection>/<L0 or L1>/`: `counts.tsv`, `fallbacks.tsv` and
  `unmatched.tsv` of each graph, as for PWN (docs/preprocessing.md §7);
- `wkt/counts.tsv`: the counts of reading the dump: entries and senses
  read and kept, the senses dropped by each reason of §2 and §3 (by part
  of speech for the first), the definitions changed by each rule of §4,
  and the titles spelled like another title;
- `wkt/titles.tsv`: the page title of every synset (§5), with the columns
  synset and title, one row per synset, sorted by synset.
