# Sample graphs

Sixteen small graphs, one for each folder of docs/graph_format.md §5, laid out
as under `data/processed/`, so that `get_graph_dir(Path("tests/graph_sample"),
graph_id)` finds each. Every file follows the format, and every property of
§4 holds, so later stages can be written and tested on them before the
preprocessing exists.

## How they were made

The three dictionaries are made up: the definitions are short English and
Japanese phrases written for these tests, not text of PWN, JWN or
Wiktionary, so no dictionary license applies. The synset names follow
PWN's form but are not PWN's; the Wiktionary ones number its senses
from 1. The senses, segments, mentions and edges were written by hand; the
positions of the mentions were found with Python's `str.find`. The edges
were then checked against the formula of §1, outside this repository.

## The three dictionaries

PWN: 15 senses of 14 headwords. `dog` has two senses; synset `00000040-n`
holds `dog` and `domestic_dog`; `bark` is both a noun and a verb. The
definition of `00000040-n` has segments 0 and 2: the numbers have a gap,
as the format allows.

JWN: 10 senses of 10 headwords, in eight of the PWN synsets. `イヌ`,
`木の皮` and `肉` have no checked sense.

Wiktionary: 8 senses of 7 headwords, one segment each. `dog` has two
senses, the second meaning a hot dog. By hand against the PWN sample:
`puppy` is no PWN node; `hot_dog` and `sausage` are nodes of pwn/all
only; `animal`, `dog`, `thing` and `bark` (v) are nodes of pwn/shared.

## What they cover

| Case | Where |
|---|---|
| a node without edges | `o'clock` in pwn/all and pwn/first |
| a node without edges into it | `hot` in pwn/all and pwn/first |
| one lemma, two parts of speech | `bark` (n, v) |
| a synset with two headwords | `00000040-n` (`dog`, `domestic_dog`; `犬`, `イヌ`), `00000070-n` (`樹皮`, `木の皮`) |
| a headword with two senses | `dog` |
| segment numbers with a gap | PWN `00000040-n`: 0 and 2 |
| a segment without a mention | PWN `00000120-a`, `00000140-r`; JWN `00000080-n` in jwn/checked/L1 |
| a surface other than the lemma | `moves` for `move` |
| `_`, `'` and `.` in lemmas | `domestic_dog`, `hot_dog`, `st._bernard`, `o'clock` |
| L0 and L1 differ | `hot dog` in `00000040-n`; `木の皮` in `00000080-n` |
| mentions that touch | `動くもの` in `00000010-n` and `00000020-n`; `犬肉` in `00000090-n` |
| a character outside the BMP before a mention | `𠮟られた犬` in `00000060-v`: `犬` is at 4 |
| senses dropped by a sense selection | first: `dog` `00000050-n`; checked: `イヌ`, `木の皮`, `肉`; shared: every PWN sense whose synset has no JWN sense |
| mentions dropped by a sense selection | `hot dog` in pwn/shared/L1; `木の皮` in jwn/checked/L1 |
| a headword kept with every sense | `dog` in wkt/pwn_shared, also its sense that means a hot dog |
| headwords dropped by a Wiktionary sense selection | pwn_all: `puppy`; pwn_shared: `puppy`, `hot_dog`, `sausage` |
| mentions dropped by a Wiktionary sense selection | `dog` in `00000006-n` (pwn_all, pwn_shared); `hot dog` in `00000004-n` (wkt/pwn_shared/L1) |
| self-references | see below |

## Numbers worked out by hand

| Graph | Nodes | Edges | Senses | Segments | Mentions | Self-references |
|---|---|---|---|---|---|---|
| jwn/all/L0 | 10 | 15 | 10 | 10 | 15 | 3 |
| jwn/all/L1 | 10 | 16 | 10 | 10 | 15 | 2 |
| jwn/checked/L0 | 7 | 10 | 7 | 8 | 12 | 2 |
| jwn/checked/L1 | 7 | 10 | 7 | 8 | 11 | 1 |
| pwn/all/L0 | 14 | 22 | 15 | 16 | 20 | 2 |
| pwn/all/L1 | 14 | 21 | 15 | 16 | 19 | 1 |
| pwn/first/L0 | 14 | 21 | 14 | 15 | 19 | 2 |
| pwn/first/L1 | 14 | 20 | 14 | 15 | 18 | 1 |
| pwn/shared/L0 | 9 | 15 | 9 | 10 | 14 | 2 |
| pwn/shared/L1 | 9 | 14 | 9 | 10 | 13 | 1 |
| wkt/all/L0 | 7 | 7 | 8 | 8 | 8 | 1 |
| wkt/all/L1 | 7 | 8 | 8 | 8 | 8 | 0 |
| wkt/pwn_all/L0 | 6 | 6 | 7 | 7 | 7 | 1 |
| wkt/pwn_all/L1 | 6 | 7 | 7 | 7 | 7 | 0 |
| wkt/pwn_shared/L0 | 4 | 5 | 5 | 5 | 6 | 1 |
| wkt/pwn_shared/L1 | 4 | 5 | 5 | 5 | 5 | 0 |

The self-references (a headword mentioned in a definition of its own
sense):

- jwn/all/L0: もの in `00000010-n`, 木 in `00000080-n`, 肉 in `00000090-n`.
- jwn/all/L1: もの, 肉. jwn/checked/L0: もの, 木. jwn/checked/L1: もの.
- pwn L0: dog in `00000040-n` (segment 2), tree in `00000080-n`
  (segment 1). pwn L1: tree.
- wkt L0: dog in `00000004-n` ("a hot dog": at L0 only `dog` is a
  headword there). wkt L1: none, since `hot dog` is one mention of
  `hot_dog`.
