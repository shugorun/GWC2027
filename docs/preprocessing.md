# Preprocessing

The preprocessing reads PWN and JWN and writes the definition graphs of
[the graph format](graph_format.md). This file says how it finds the
mentions that make the edges, and why each step is as it is (paper
Sections 3.1 and 5.1, Appendix F). The data and analyzers, with their
versions, are in [data_sources.md](data_sources.md); Wiktionary is in
[wiktionary.md](wiktionary.md).

| Script | Writes |
|---|---|
| `graphs/01_analyze_definitions.py --dictionary jwn` (and `pwn`) | `data/results/build_graph/analysis/<dictionary>/`: the segments and their stored analysis |
| `graphs/02_build_graph.py` | `data/processed/<dictionary>/<sense selection>/<L0 or L1>/`: the files of each of the ten graphs; their counts under `data/results/build_graph/` |
| `graphs/04_find_kernel_and_core.py --graph <graph>` | `data/results/kernel_and_core/<graph>/`: the Kernel, the components and the Core ([kernel_and_core.md](kernel_and_core.md)) |

On a desktop computer the analysis took about an hour for PWN and half an
hour for JWN, and building the ten graphs from the stored analysis a few
minutes. The paper uses `pwn/shared/L1`, `pwn/all/L1` and `jwn/all/L1`;
the other sense selections and the graphs at L0 are built too.

## 1. Policy

The preprocessing follows the usual recipe of definition-graph studies:
keep the content tokens, bring each to its base form, and match it to the
dictionary's headwords. Beyond that recipe it has only rules that meet all
of these conditions:

1. The basis is a published standard: the UD guidelines and treebanks, the
   NINJAL rules for short units, PWN's own files and procedures (morphy),
   or the way a dictionary writes its own entries. Numbers or examples
   taken from the graphs are never the basis of a rule.
2. The rule fits in one sentence.
3. No word list is made for it; a published list is used whole.
4. The run counts how often the rule applies and writes the count (§7).

One criterion is applied in the same way to both languages. Differences
that come from the languages or from the dictionaries are reported, not
repaired. The only differences handled are those that come from the
preprocessing's own choice of unit: Japanese short units split affixes
from their words, which English tokens do not.

## 2. Input

- **Headwords and senses.** PWN: the `index.*` files of WNDB (adjective
  satellites count as `a`). JWN: the Japanese words and senses of
  `wnjpn.db`. Every headword is a node of the graphs its senses belong to;
  no class of headwords is left out, and spelling variants stay separate
  nodes.
- **Definitions.** Both come from the `synset_def` table of `wnjpn.db`:
  the Japanese rows for JWN and the English rows for PWN. Besides one
  English row per synset that holds the whole gloss, NICT stored the parts
  of each definition (usage examples, labels and notes removed) one per
  row, and the Japanese rows translate them row by row. Each synset has
  two English rows numbered 0; the first of them, in table order, that
  equals the WNDB gloss (after stripping whitespace at both ends) is the
  whole gloss and is left out. Every other row is one segment; its
  `segment_index` is the row's `sid`.
- `wnjpn.db` holds at most nine rows per synset (`sid` 0 to 8). For the
  13 synsets whose gloss continues after the ninth row's text, the parts
  that are lost (the `;`-separated parts of the rest of the gloss that are
  not usage examples, 27 in all) are counted, not restored: their Japanese
  translations do not exist.
- **Text fixes.** Each row is stripped of whitespace at both ends, and the
  XML character entities left in it (`&amp;`, `&lt;`, `&gt;`) are
  restored. Nothing else is changed: parentheses, quoted words and inner
  spaces stay.
- **Sense selections.** The five of the graph format. The comparison of
  the two languages uses `jwn/all` and `pwn/shared`, which hold exactly
  the same synsets.

## 3. Analysis

Each segment is analyzed on its own, as one sentence.

- **Japanese.** Sudachi (split mode A, the full dictionary, its default
  configuration without `IgnoreYomiganaPlugin`) gives the tokens, their
  `dictionary_form` (the base form), surface, `normalized_form` and
  Sudachi's part-of-speech tags. `IgnoreYomiganaPlugin` is left out
  because it joins a parenthesized reading of up to four kana to the word
  before it, which would change the text. A token with no characters is
  left out and counted. Stanza's Japanese models then tag Sudachi's tokens
  other than 空白 tokens, given as a list of strings: UPOS, head and
  relation. Stanza's own Japanese lemma is not used. 空白 tokens are kept,
  without a head.
- **English.** Stanza gives the tokens, the words of multi-word tokens
  (each with its character offsets), UPOS, the PTB tag, the lemma, head and
  relation. A word that Stanza gives no lemma, or a lemma that tokens.tsv
  cannot hold, takes its surface, and one it gives no PTB tag takes none;
  each is counted.
- **Verb hint.** Every segment of a PWN verb synset is given to Stanza with
  `to ` in front, because PWN writes verb definitions as verb phrases that
  begin with the bare verb, and many English verbs have the same form as
  nouns. The hint is aligned when the first token is "to" at characters 0
  to 2 and no other token starts before character 3; otherwise the run
  stops. The hint token is then removed: offsets are shifted back, a token
  attached to the hint takes the hint's head and relation (counted), and
  the hint is never part of a mention. Definitions of other parts of
  speech are already natural phrases and get no hint. Wiktionary's verb
  definitions already begin with "To", so they get no hint either.
- **Stored analysis.** The analysis of each dictionary is done once and
  stored, one record per token: segment, position, surface, offsets, base
  form, normalized form (Japanese), UPOS, the language-specific tag, head
  (a position in the segment's stored tokens; the root has none) and
  relation. Every graph is built from the stored analysis, so matching is
  tested without the models. The torch thread count is fixed and recorded.
  Only the segments of synsets that have a sense in the dictionary are
  analyzed: `wnjpn.db` has Japanese rows for every synset, but about half
  of them have no Japanese sense and belong to no JWN graph. The analyzed
  segments are stored too, and a graph build stops if the segments it
  makes from the dictionary files differ from them.

## 4. Content and function tokens

Applied in this order:

1. A token whose UPOS is an open class (ADJ ADV INTJ NOUN PROPN VERB) is a
   content token. A pronoun whose language-specific tag is a common noun
   (PTB `NN` or `NNS` in English, Sudachi's 名詞-普通名詞 in Japanese) is
   a content token and a noun: someone, somebody, nobody, nothing. UD calls
   these words pronouns, but PTB tags them as nouns and PWN lists someone
   as a noun meaning a human being.
2. These are function tokens even after step 1:
   - a member of a fixed expression: UD joins grammaticized expressions
     (に対して, ている, because of, such as) by the relation fixed, and a
     member does not keep its own meaning;
   - a token Sudachi tags 接頭辞 or 接尾辞: an affix is part of a word in
     NINJAL's short units and inside the word in UD's long-unit Japanese
     treebank, as English affixes are inside English tokens;
   - a token Sudachi tags 補助記号 (punctuation) or 空白 (space).
3. Every other token is a function token.

So particles, auxiliary verbs (be, the light verb する), determiners,
numbers and negation are function tokens, and the subsidiary verbs after
て or で are members of fixed expressions, as in the UD Japanese GSD
treebank.

## 5. Mentions of one token

- **Part of speech.** UPOS NOUN and PROPN give `n`, VERB `v`, ADJ `a` and
  ADV `r`; a pronoun made a content token gives `n`. INTJ gives none, and
  the token is counted as unmatched.
- **Matching keys**, tried in order with that part of speech:
  - English: the Stanza lemma and the surface, each spelled as lemmas
    are spelled (lowercased and without accents, by
    `make_pwn_style_lemma`; PWN's definitions hold no accented letter,
    so for PWN this is plain lowercasing); WordNet's morphy applied to
    that spelling of the surface, as in WordNet 3.0
    `lib/morph.c`. A word in the exception list gets only its listed base
    forms, the first in the list's order that is a headword, and none when
    it is listed with itself first (verb.exc lists "feed feed fee", so feed
    never gets fee); any other word gets the detachment rules in their
    table order (nouns ending in "ss" or of two letters or fewer get none;
    a noun ending in "ful" is reduced without it and gets it back; adverbs
    use the exception list only). WordNet's own search (`src/wn.c`) also
    looks up the word as entered before its base forms. Unlike WordNet, a
    form counts as a headword only as spelled, without the spelling
    variants WordNet's index lookup also tries (hyphens and underscores
    swapped or removed, periods removed), as for every other key; on the
    words of the PWN segments this changes morphy's result for about 40
    occurrences, all of hyphenated words. The other two differences from
    `morph.c` change no edge; `src/defgraph/build_graph/morphy.py` names
    them.
  - Japanese: `dictionary_form`, the surface, `normalized_form`.
- **Another part of speech.** When no key finds a headword, the keys taken
  from the surface (English: Stanza lemma, surface, morphy for each part of
  speech; Japanese: `dictionary_form`, surface; never the normalized form)
  are tried in that order with the other parts of speech; morphy's base
  forms count as one key, under each part of speech those morphy gives for
  it. The first key that is a headword under any of them decides: under
  exactly one other part of speech, that one is used; under several, the
  token is dropped.
  This rests on the dictionary listing the word under one part of speech
  only; UD and the dictionaries assign parts of speech by different
  conventions (JWN lists some verbal nouns only as verbs, others only as
  nouns).

Every key used after the first, every other part of speech and every
dropped token is counted (§7).

## 6. Mentions of two or more tokens (L1)

At L0 every mention is one token (§5). At L1 the preprocessing goes from
left to right; at each token it takes the longest candidate span of two or
more consecutive tokens of the segment and continues after it. Where no
candidate starts, the token is matched as in §5.

- **Keys** of a span, tried in order: the span's text with its last token
  replaced by that token's base form (Stanza lemma, Sudachi
  `dictionary_form`); then the span's text as written. The span's text is
  the segment's characters from the span's start to its end; in English it
  is spelled as lemmas are, by `make_pwn_style_lemma` (lowercased,
  without accents, spaces as `_`; so duck-billed and parkinson's are
  spelled as written); in Japanese it is used as it is. A key may spell any headword.
- **Conditions.** A span is a candidate only if:
  1. it holds a content token, or it is exactly one whole non-functional
     fixed expression (below);
  2. it does not hold only part of a fixed expression;
  3. every closed-class token in it has its head inside the span, except
     the members of a fixed expression when the span is exactly that
     expression. A closed-class token is a token that step 1 of §4 does
     not make a content token, a member of a fixed expression, or a token
     Sudachi tags 補助記号; an affix (接頭辞, 接尾辞) never is one, whatever
     its UPOS, because it is part of a word, and a 空白 token, which has no
     head, is not checked. The root has no head, so a closed-class token
     that is the root fails this condition. Function words attach in UD to
     the word they belong to, so one that attaches outside the span is not
     part of the span's word: "used to treat" is not used_to, and
     "において" is not におい.
- **Whole fixed expressions.** A fixed expression is a set of tokens joined
  by fixed, followed transitively; its chain head is the member that is not
  attached by fixed. When the chain head's relation, with any subtype
  removed, is not one of the functional relations of the CoNLL 2018
  evaluation (aux cop mark det clf case cc), the expression works as a
  short adverbial, and it is a mention when a key spells a headword
  (more_than, as_well, of_course). Functional ones (in order to, because
  of) never are.
- **Part of speech.** The center token is the token of the span, other
  than a 空白 token, whose head is outside the span; if there are several,
  the last one. Its UPOS gives the part of speech as in §5. If the key
  spells no headword with it, or if the center token's UPOS gives none (of
  in of course), the one part of speech under which the key spells a
  headword is used; if there are several, the key gives none and the next
  key is tried. A span with no key left is passed over, and shorter spans
  at the same start are tried.
- Expressions whose parts are apart (give it up) are not matched: a span
  is consecutive tokens.

## 7. Output and counts

The five files, the manifest and the run record of each graph are as in
the graph format. The counts are written outside the graph folders, under
`data/results/build_graph/<graph>/`, for each graph over its own segments:

- `counts.tsv` (name, value): the text fixes, the synsets cut by the
  nine-row limit and their lost segments (and any nine-segment synset whose
  last segment is not found in the gloss), the verb hints and the tokens
  attached to them, the tokens left out, the multi-word token splits, the
  Stanza words without a lemma or a PTB tag, the function tokens by reason,
  the pronouns made nouns, the spans passed over by each condition, the
  mentions of each kind, and, for a sense selection other than `all`, the
  `all` graph's mentions dropped because their headword is not a node;
- `fallbacks.tsv` (kind, form, lemma, part of speech, count): each surface,
  normalized-form, morphy and other-part-of-speech key used, the span keys
  as written, and the span parts of speech decided without the center
  token's;
- `unmatched.tsv` (reason, form, UPOS, count): the content tokens that end
  without a mention, by reason (no headword, several parts of speech, no
  part of speech).

`counts.tsv` lists every counter of the graph's dictionary, with 0 for a
rule that never applies. A function token is counted under one reason: a
token that step 1 of §4 does not make a content token under "closed class"
(a 空白 token, which has no UPOS, under Sudachi punctuation or space), and
any other under the first step-2 rule that applies. A span passed over is
counted under the first condition of §6 it fails, in their order. The
mentions of each kind and the fallbacks are those of the graph's own
mentions: in a sense selection other than `all`, a mention of the `all`
graph whose headword is not a node is counted only as dropped, so the
mentions of each kind add up to the rows of `mentions.tsv`.

The stored analysis has its own run record. The run record of a graph lists
the SHA-256 of the stored analysis it reads (its tokens, events, segments,
run record and, for JWN, the Sudachi configuration), and copies the
analysis run record's entries for the Stanza models and the Sudachi files.

## 8. Limitations

- A mention stands for a headword, not a sense, and a spelling can belong
  to two words: up_to in "up to 50 feet", 時に in "〜する時に", 年頃 in
  "1900年頃", none (the canonical hour) and one in "no one".
- JWN's definitions are translations and keep some mistranslations
  (fishers as 漁師).
- be is almost never a mention, and verbs with a preposition (look at,
  care for) are matched as the verb alone.
- Stanza sometimes splits a word wrongly (cannon as can + non).
- Stanza's tagging of Sudachi's tokens is not measured, and no error rate
  of the preprocessing is measured.
- The CoNLL 2018 list of functional relations was made for evaluation; it
  is used here to tell functional fixed expressions from adverbial ones.
- The fallback to another part of speech is a design choice (§5).
