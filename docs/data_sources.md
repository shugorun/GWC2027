# Data sources

Where each resource came from, its version and its checksums. None of
them is in this repository: download each into the place given under
**Stored as**, below `data/raw/`, which git does not track. The data
published with the paper (README, Data) hold the definitions of PWN, JWN
and Wiktionary, under the terms given below.
When downloading a resource again, check that its SHA256 matches the one
recorded here before using it.

| Resource | Version used | License |
|---|---|---|
| Japanese WordNet (`wnjpn.db`), with the English definitions of PWN | 1.1 | NICT WordNet-Japan license |
| Princeton WordNet (WNDB files and exception lists) | 3.0 | WordNet 3.0 license |
| English Wiktionary through Wiktextract (kaikki.org) | dump of 2026-09-02 | CC BY-SA 4.0 and GFDL |
| Sudachi dictionary, full edition | 20260723 | Apache License 2.0 |
| Stanza models, English and Japanese | 1.14.0 | Apache License 2.0 (models from treebanks under their own licenses) |

The scripts write everything they build from these resources under
`data/processed/` and `data/results/`, which git does not track either.

## JWN (Japanese WordNet) 1.1

- **Source**: https://github.com/bond-lab/wnja/releases/tag/v1.1 (NICT / Francis Bond / Takayuki Kuribayashi)
- **Format**: an sqlite3 database (`wnjpn.db.gz`) holding JWN and PWN 3.0 together
- **Downloaded**: 2026-09-13
- **Stored as**: `data/raw/jwn/wnjpn.db.gz` (compressed, as downloaded) / `data/raw/jwn/wnjpn.db` (unpacked, the file actually used)
- **SHA256 (wnjpn.db.gz)**: `64a14dcfe3ba296566e91a70a2fc0616e85cf2ee7b7fd8cdcbc66c8b12a505a5`
- **SHA256 (wnjpn.db)**: `a8e749c4a356bf93d0b5de505bca8b21e13746f5728f76819728e8b4c3305a12`
- **Tables**: `word`, `sense`, `synset`, `synset_def`, `synset_ex`, `synlink`, `variant`, `ancestor`, `xlink`, `link_def`, `pos_def`
- **Counts checked**: `word` 249,121 rows (jpn 93,834 / eng 155,287, the same as the official release notes), `synset` 117,659, `synset_def` 389,913
- **License**: the NICT WordNet-Japan license (full text kept in `data/raw/jwn/LICENSE.txt`). Changing and redistributing it is allowed free of charge, commercial use included, on condition that the copyright notice and license text stay in every copy and that NICT's name is not used for promotion. The copyright notice that the license asks to keep ("Japanese WordNet Copyright 2009-2011 by the National Institute of Information and Communications Technology (NICT); 2012-2015 by Francis Bond; 2016-2017 Francis Bond, Takayuki Kuribayashi. All rights reserved.") is in the LICENSE of the v1.1 tag, https://github.com/bond-lab/wnja/blob/v1.1/LICENSE, but not in the later copy kept in `data/raw/jwn/LICENSE.txt`, so the published data carry the v1.1 one.

## PWN (Princeton WordNet) 3.0

- **Source**: https://wordnetcode.princeton.edu/3.0/WNdb-3.0.tar.gz (official, Princeton University)
- **Format**: WNDB flat files (`dict/index.{noun,verb,adj,adv,sense}`, `dict/data.{noun,verb,adj,adv}`). A synset ID is an 8-digit byte offset plus a one-letter part of speech (for example `07125096` + `n`)
- **Downloaded**: 2026-09-13
- **Stored as**: `data/raw/pwn/WNdb-3.0.tar.gz` (compressed, as downloaded) / `data/raw/pwn/dict/` (unpacked, the files actually used)
- **SHA256 (WNdb-3.0.tar.gz)**: `658b1ba191f5f98c2e9bae3e25c186013158f30ef779f191d2a44e5d25046dc8`
- **Exception lists (`dict/{noun,verb,adj,adv}.exc`)**: irregular word forms and their base forms (for example `leaves leaf leave`, `geese goose`), used by WordNet's morphy procedure, the last key tried for an English base form (after Stanza's lemma and the surface; see `docs/preprocessing.md`). They are not in the database-only release above (WNdb-3.0.tar.gz), so these four files were taken from the full release https://wordnetcode.princeton.edu/3.0/WordNet-3.0.tar.gz and put into `dict/`
  - **Downloaded**: 2026-09-14
  - **Stored as**: `data/raw/pwn/WordNet-3.0.tar.gz` (as downloaded, 11.5 MB)
  - **SHA256 (WordNet-3.0.tar.gz)**: `640db279c949a88f61f851dd54ebbb22d003f8b90b85267042ef85a3781d3a52`
  - **SHA256 (noun.exc)**: `2b5d675c380b39ecf595af9fa9d4e7feb1d58c643b0bff08c40ed5bfe41fab7a` (2,054 lines)
  - **SHA256 (verb.exc)**: `dbbcf9a601b2d77e934e413b91d90e88ec7f933a8b77cfc00602a923b891b42c` (2,401 lines)
  - **SHA256 (adj.exc)**: `8824cc24bbedd797b9702316b27f07cd4c2b76b629539f0a1276f03926758016` (1,490 lines)
  - **SHA256 (adv.exc)**: `e7291461b629abfe63301bbe1998cee09fd575ed7107abd7ea9763adb05bf0a8` (7 lines)
- **License**: the Princeton WordNet license (full text kept in `data/raw/pwn/LICENSE.txt`; the same text is also at the top of every data file). Worded like the NICT license of JWN: changing and redistributing it is allowed free of charge, on condition that the copyright notice stays and Princeton's name is not used for promotion.
- **Checked against the copy inside JWN (`wnjpn.db`, src='eng30')**: for the synset offsets `07125096` (expletive) and `14123044` (measles), the gloss of the official WNdb-3.0 is identical to the English gloss in `wnjpn.db`. The `synset` table of `wnjpn.db` also has 117,659 rows with `src='eng30'`, the same as the official PWN 3.0 statistics (117,659 synsets, 155,287 words, 206,941 senses). So NICT's redistribution shows no change of content. The official Princeton release is taken as correct for synset IDs, PWN lemmas and senses.
- **Definitions read from `wnjpn.db`**: besides one English `synset_def` row per synset that holds the whole gloss, NICT stored the parts of each gloss's definition (usage examples, labels and notes removed), one per row, numbered by `sid`; the Japanese rows translate them row by row. These English rows are the PWN segments. `wnjpn.db` holds at most nine such rows per synset (`sid` 0-8), so 13 synsets lose 27 trailing segments. The WNDB gloss is read to tell, among the two English rows numbered 0, the one that holds the whole gloss.

## Wiktionary (English, through kaikki.org / Wiktextract)

- **Source**: https://kaikki.org/dictionary/raw-wiktextract-data.jsonl.gz, the raw [Wiktextract](https://github.com/tatuylonen/wiktextract) data of the English edition of Wiktionary (Tatu Ylonen), listed on https://kaikki.org/dictionary/rawdata.html. The page says it was extracted from the enwiktionary dump dated 2026-09-02; the English data built from it names Wiktextract commit 1a05e46 and Wikitextprocessor commit e3d6d4e.
- **Format**: one JSON object per line, for every language of the English Wiktionary (gzip-compressed). Only the entries with `lang_code` "en" are read; see [wiktionary.md](wiktionary.md)
- **Downloaded**: 2026-10-08 (the server gave Last-Modified 2026-10-03 08:24:38 GMT and the same size as the file)
- **Stored as**: `data/raw/wkt/raw-wiktextract-data.jsonl.gz` (compressed, as downloaded, 2,981,058,381 bytes; it is read compressed and never unpacked)
- **SHA256**: `3dac8a09e57827bef493e2e6b552fe917bf3b1fc55dee05c4e4a3702aff5dbdb`
- **Updates**: the file at that address is replaced about once a week, so a later download gives other data. Check the SHA256 above before using a copy.
- **License**: Wiktionary's text is under the Creative Commons Attribution-ShareAlike License (CC BY-SA 4.0) and the GNU Free Documentation License; the extracted data carry the same terms. The published data reuse the definitions under CC BY-SA 4.0 and name the page of each one (`titles.tsv`, docs/wiktionary.md §5), whose history lists its authors.

---

# Analyzers

The version of each analyzer and the SHA256 of its model files. The
versions are pinned by `pyproject.toml` (the direct dependencies) and
`uv.lock` (every package, the indirect ones included); the packages are
installed into `.venv/` (ignored by git, rebuilt with `uv sync`).

## Sudachi (Japanese)

- **Analyzer**: [SudachiPy](https://github.com/WorksApplications/SudachiPy) 0.6.11 (Python bindings of sudachi.rs, written in Rust)
- **Dictionary edition**: full, the edition with the most entries (Works Applications describe it as the core dictionary plus many proper nouns and technical terms). The core edition was not compared.
- **Configuration**: SudachiPy 0.6.11's default configuration with `IgnoreYomiganaPlugin` removed from the input-text plugins. That plugin joins a parenthesized reading of up to four kana to the word before it (電流（アンペア） becomes one token), which changes the text. Removing it changes 41 of the 135,692 Japanese `synset_def` rows, only by splitting such brackets apart. Each run record holds the configuration.
- **Dictionary package**: `sudachidict-full` 20260723 (on PyPI only as a source distribution, whose build script downloads the binary below during installation)
- **Source of the dictionary itself (the actual model file)**: https://d2ej7fkh96fzlu.cloudfront.net/sudachidict/sudachi-dictionary-20260723-full.zip (official, Works Applications)
- **Downloaded**: 2026-09-13
- **Stored as**: `data/raw/sudachi/sudachi-dictionary-20260723-full.zip` (the zip as downloaded) / `data/raw/sudachi/sudachi-dictionary-20260723/system_full.dic` (the unpacked dictionary)
- **SHA256 (zip)**: `fc87525a4c7639ea46d81a3e4e3976853240ec07e3db3991190c920a02efe107`
- **SHA256 (system_full.dic)**: `8f57318aa7e983da7eff1a9c10b733221e6428622faaee78526e0e33f30734de`
- **Checked after installation**: the SHA256 of `sudachidict_full/resources/system.dic` in `.venv` is identical to the separately downloaded file above (nothing changed or broken)
- **License**: Apache License 2.0 (full text kept in `data/raw/sudachi/sudachi-dictionary-20260723/LICENSE-2.0.txt`). Changing and redistributing it are both allowed.
- **Trial**: 「国立国語研究所で自然言語処理の研究をしている」 analyzed in split modes A, B and C gives the expected difference in granularity (for example 「国立国語研究所」 is one token in mode C and four, 「国立」「国語」「研究」「所」, in mode A).

## Stanza (English and Japanese)

- **Analyzer**: [Stanza](https://github.com/stanfordnlp/stanza) 1.14.0 (Stanford NLP Group, based on PyTorch)
- **Processors used**: English: `tokenize`, `mwt`, `pos`, `lemma` and `depparse`. Japanese: `pos`, `lemma` and `depparse` on Sudachi's tokens, given pre-tokenized (the Japanese `tokenize` model is stored but not loaded). Constituency, sentiment, ner and coref are not used.
- **English models** (Stanza 1.14.0's English default, given explicitly): tokenize=combined_nocharlm, mwt=combined, pos=combined_charlm, lemma=combined_nocharlm, depparse=combined_charlm. The charlm models also need the pretrained word vectors (conll17) and the forward and backward character language models (1billion).
- **Japanese models** (Stanza 1.14.0's Japanese default, "combined": the UD Japanese GSD treebank plus Stanza's own hand-parsed verb phrases): pos=combined_charlm, lemma=combined_nocharlm, depparse=combined_charlm, with the pretrained word vectors (conll17) and the forward and backward character language models (conll17).
- **Source of the models**: https://huggingface.co/stanfordnlp/stanza-en and https://huggingface.co/stanfordnlp/stanza-ja (official, Stanford NLP Group), version v1.14.0
- **Downloaded**: 2026-09-13 (English, with `stanza.download()`); 2026-10-03 (English depparse and the Japanese models, file by file, MD5 checked against the manifest)
- **Stored as**: `data/raw/stanza/en/{tokenize,mwt,pos,lemma,depparse,pretrain,forward_charlm,backward_charlm}/*.pt` and `data/raw/stanza/ja/{tokenize,pos,lemma,depparse,pretrain,forward_charlm,backward_charlm}/*.pt`, with the manifest in `data/raw/stanza/resources.json`. Processors that are not used were not kept.
- **Checksums**: the MD5 of every file matches the official Stanza manifest (`resources_1.14.0.json`, the same as `data/raw/stanza/resources.json`). Their SHA256, recorded for this repository:

| File | SHA256 |
|---|---|
| `en/tokenize/combined_nocharlm.pt` | `0b67d0cc24bf9461176d854ca891706616a6eea3a7f698ccf085fcf559fa87ec` |
| `en/mwt/combined.pt` | `5f7579111def1f6212c98fa8154ff964bf0eafb9218845ecfa3a1d5a931be237` |
| `en/pos/combined_charlm.pt` | `e9952f2e2943a583cb7af7150140ec66197bbe046b671fe020324b0f877190eb` |
| `en/lemma/combined_nocharlm.pt` | `775d42962ae209d4ff2fc3a799a9438333a44aa6ede3a7368dc07afd573d79d3` |
| `en/pretrain/conll17.pt` | `edde4c195f91ba45aab3f3a6254202011f284559da8a5ead5e62ce522f819c5e` |
| `en/forward_charlm/1billion.pt` | `8a32ac2226dda8ea5d30f2a15fe3f835639977f299cfda315ce1b8a656596fd2` |
| `en/backward_charlm/1billion.pt` | `5d8cb2306650e4fc2b4f7517cc0fb33b38269e05bbf8d05e712e481471052225` |
| `en/depparse/combined_charlm.pt` | `862b1edda8fc9c371164650d4fbeb222f27b8da86ebfce696a87d478ea036fae` |
| `ja/tokenize/combined_nocharlm.pt` | `27abc44406a1e8b3f0542d4b02a9a0fc65f6194fb470d790846a43d78bbd561e` |
| `ja/pos/combined_charlm.pt` | `78855650c9f5e515a240d6dc0535c4ff0a8e6bbbc603dc1f99d545c4acd7eb26` |
| `ja/lemma/combined_nocharlm.pt` | `a4bf090a9c36fbfb0cce1e47a9f29527552ec876c5f7b4467986c553b44d1194` |
| `ja/depparse/combined_charlm.pt` | `145ee376a8be9ec5a7a44c4aa9c5386da7d4f348dc8044193a1a84e36d22b8c8` |
| `ja/pretrain/conll17.pt` | `eb0ff883d8c624b53cbb90ea004dd933e4a1700afe1eeea3959090a4ef055a0a` |
| `ja/forward_charlm/conll17.pt` | `f973dfb794ce283b3a95c4e375bbe0977b1430e2169ceb51490111c07ae80706` |
| `ja/backward_charlm/conll17.pt` | `023c2a012026acd8206c1bf135ac0fb50d7e816b5707ecd896cee8115c355761` |

- **License**: Stanza is under the [Apache License 2.0](https://github.com/stanfordnlp/stanza/blob/main/LICENSE). Each model comes from the treebanks it was trained on (Universal Dependencies and others), mostly under CC BY-SA licenses.
- **Trial**: "A dog is a domesticated carnivorous mammal that typically has a long snout." gives the expected lemmas and parts of speech, such as `is` -> lemma `be` / AUX and `domesticated` -> lemma `domesticate` / VERB.

# Procedures followed

- **WordNet's morphy**: `lib/morph.c` and, for searching the word as entered before its base forms, `src/wn.c` of WordNet 3.0 (both in `data/raw/pwn/WordNet-3.0.tar.gz`).
- **UD part-of-speech classes**: the open and closed classes of the UD guidelines, https://universaldependencies.org/u/pos/
- **Functional relations**: the list `aux cop mark det clf case cc` of the CoNLL 2018 shared task evaluation script, https://universaldependencies.org/conll18/conll18_ud_eval.py

# Solver

## OR-Tools CP-SAT (listing the minimum grounding sets of sampled subgraphs)

- **Solver**: [OR-Tools](https://github.com/google/or-tools) 9.15.6755 (Google; only the CP-SAT solver of `ortools.sat.python.cp_model` is used)
- **Used for**: listing every minimum grounding set of sampled subgraphs of 20 to 60 nodes, to compare grounding shares with the minimum-set share (`src/defgraph/validation/minimum_sets.py`; see [grounding.md](grounding.md) §5). It runs on one worker with a fixed seed and a deterministic time limit, so the same subgraph is listed the same way on every machine. Pinned by `pyproject.toml` and `uv.lock`.
- **License**: Apache License 2.0
