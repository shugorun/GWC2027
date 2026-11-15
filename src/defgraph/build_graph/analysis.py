"""Run the analyzers on segments (docs/preprocessing.md §3).

The only module that imports Sudachi, Stanza and torch. Japanese segments
are split by Sudachi (split mode A, the full dictionary, its default
configuration without IgnoreYomiganaPlugin), and Stanza tags Sudachi's
tokens other than spaces with UPOS, heads and relations. English segments
are analyzed by Stanza alone, each as one sentence; every segment of a
verb synset gets the verb hint, which is removed again afterwards. Every
token's surface is checked to be the segment's characters at its offsets.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import stanza
import torch
from sudachipy import Config, Dictionary, SplitMode

from defgraph.build_graph.events import (
    EMPTY_SUDACHI_TOKENS,
    MISSING_LANGUAGE_TAGS,
    MISSING_LEMMAS,
    MULTI_WORD_TOKEN_SPLITS,
    TOKENS_ATTACHED_TO_HINT,
    UNSTORABLE_LEMMAS,
    VERB_HINTS,
    Event,
)
from defgraph.build_graph.tokens import (
    ENGLISH_NOUN_TAGS,
    OPEN_CLASSES,
    PRONOUN_UPOS,
    SUDACHI_SPACE_CLASS,
    SUDACHI_TAG_SEPARATOR,
    TSV_FORBIDDEN_CHARACTER,
    Token,
)
from defgraph.graph.types import Segment

VERB_HINT = "to "
IGNORED_SUDACHI_PLUGIN = "IgnoreYomiganaPlugin"
# The folders of the installed packages whose files the Japanese analysis
# reads: Sudachi's configuration and character definitions, and the full
# dictionary.
SUDACHI_RESOURCE_FOLDERS = (
    ("sudachipy", "resources"),
    ("sudachidict_full", "resources"),
)
# Stanza starts a new sentence only at a blank line (tokenize_no_ssplit),
# and no segment holds a line break, so one segment is one sentence.
SEGMENT_SEPARATOR = "\n\n"


def set_thread_count(thread_count: int) -> None:
    """Fix the number of threads torch uses, so that runs give the same bytes.

    Parameters
    ----------
    thread_count
        The number of threads.
    """
    torch.set_num_threads(thread_count)


def check_device(*, is_on_gpu: bool) -> None:
    """Stop if the GPU is asked for but torch cannot use one.

    Stanza itself would fall back to the CPU without a word, and the run
    record would then name the wrong device.

    Parameters
    ----------
    is_on_gpu
        Whether Stanza is to run on the GPU (CUDA).

    Raises
    ------
    ValueError
        If is_on_gpu is True and torch sees no CUDA device.
    """
    if is_on_gpu and not torch.cuda.is_available():
        message = "the GPU was asked for, but torch sees no CUDA device"
        raise ValueError(message)


def make_sudachi_config() -> tuple[Any, str]:
    """Make Sudachi's default configuration without IgnoreYomiganaPlugin.

    That plugin joins a parenthesized reading of up to four kana to the
    word before it, which would change the text (docs/preprocessing.md §3).

    Returns
    -------
    tuple[Any, str]
        The configuration, and the same as JSON for the run record.
    """
    default_file = resources.files("sudachipy").joinpath("resources/sudachi.json")
    default = json.loads(default_file.read_text(encoding="utf-8"))
    plugins = []
    for plugin in default["inputTextPlugin"]:
        if not plugin["class"].endswith(IGNORED_SUDACHI_PLUGIN):
            plugins.append(plugin)
    config = Config(inputTextPlugin=plugins)
    return config, config.as_jsons()


def list_sudachi_files() -> dict[str, Path]:
    """List the files of Sudachi that the Japanese analysis reads.

    Returns
    -------
    dict[str, Path]
        A name inside the installed packages, such as
        "sudachipy/resources/char.def" -> the file, for every file of the
        folders in SUDACHI_RESOURCE_FOLDERS.
    """
    sudachi_files = {}
    for package, folder_name in SUDACHI_RESOURCE_FOLDERS:
        folder = Path(str(resources.files(package).joinpath(folder_name)))
        for path in sorted(folder.iterdir()):
            if path.is_file():
                sudachi_files[f"{package}/{folder_name}/{path.name}"] = path
    return sudachi_files


def check_surface(token: Token, segment: Segment) -> None:
    """Raise unless a token's surface is the segment's characters at its offsets.

    Parameters
    ----------
    token
        The token.
    segment
        Its segment.

    Raises
    ------
    ValueError
        If the surface differs.
    """
    if segment.segment[token.start : token.end] != token.surface:
        message = (
            f"{segment.synset} {segment.segment_index}: token {token.surface!r} is not"
            f" the text at {token.start}-{token.end}"
        )
        raise ValueError(message)


class JapaneseAnalyzer:
    """Sudachi's tokens of a Japanese segment, tagged by Stanza.

    Parameters
    ----------
    stanza_dir
        The folder of Stanza's models (data/raw/stanza).
    is_on_gpu
        Whether Stanza runs on the GPU (CUDA) instead of the CPU.
    """

    def __init__(self, stanza_dir: Path, *, is_on_gpu: bool) -> None:
        check_device(is_on_gpu=is_on_gpu)
        config, self.sudachi_config = make_sudachi_config()
        self._sudachi = Dictionary(config=config, dict="full").create()
        self._stanza = stanza.Pipeline(
            "ja",
            dir=str(stanza_dir),
            processors="tokenize,pos,lemma,depparse",
            tokenize_pretokenized=True,
            use_gpu=is_on_gpu,
            download_method=None,
            logging_level="WARN",
        )

    def analyze(self, segments: Sequence[Segment], events: list[Event]) -> list[Token]:
        """Analyze a batch of segments.

        Parameters
        ----------
        segments
            The segments, in order.
        events
            Events to add to: "empty Sudachi tokens left out".

        Returns
        -------
        list[Token]
            The tokens of every segment, in segment order and then by
            position. 空白 tokens have no UPOS, head or relation.

        Raises
        ------
        ValueError
            If Stanza returns another number of sentences or words than it
            was given, or a token's surface is not the text at its offsets.
        """
        sudachi_tokens_by_segment = []
        stanza_input = []
        for segment in segments:
            sudachi_tokens = self._split(segment, events)
            sudachi_tokens_by_segment.append(sudachi_tokens)
            words = [m.surface() for m in sudachi_tokens if not _is_space(m)]
            stanza_input.append(words)
        sentences = self._stanza(stanza_input).sentences
        if len(sentences) != len(segments):
            message = f"Stanza gave {len(sentences)} sentences for {len(segments)}"
            raise ValueError(message)
        tokens: list[Token] = []
        for segment, sudachi_tokens, sentence in zip(
            segments, sudachi_tokens_by_segment, sentences, strict=True
        ):
            tokens.extend(
                _make_japanese_tokens(segment, sudachi_tokens, sentence.words)
            )
        return tokens

    def _split(self, segment: Segment, events: list[Event]) -> list[Any]:
        """Split a segment with Sudachi, leaving out tokens with no characters."""
        sudachi_tokens = []
        for sudachi_token in self._sudachi.tokenize(segment.segment, SplitMode.A):
            if sudachi_token.begin() == sudachi_token.end():
                name = EMPTY_SUDACHI_TOKENS
                events.append(Event(segment.synset, segment.segment_index, name))
            else:
                sudachi_tokens.append(sudachi_token)
        return sudachi_tokens


def _is_space(sudachi_token: Any) -> bool:
    return bool(sudachi_token.part_of_speech()[0] == SUDACHI_SPACE_CLASS)


def _make_japanese_tokens(
    segment: Segment, sudachi_tokens: list[Any], words: list[Any]
) -> list[Token]:
    """Join Sudachi's tokens and Stanza's tags into the segment's tokens."""
    positions = [index for index, m in enumerate(sudachi_tokens) if not _is_space(m)]
    if len(positions) != len(words):
        message = (
            f"{segment.synset}: Stanza gave {len(words)} words for {len(positions)}"
        )
        raise ValueError(message)
    word_by_position = dict(zip(positions, words, strict=True))
    tokens = []
    for position, sudachi_token in enumerate(sudachi_tokens):
        word = word_by_position.get(position)
        head = None
        if word is not None and word.head > 0:
            head = positions[word.head - 1]
        token = Token(
            synset=segment.synset,
            segment_index=segment.segment_index,
            position=position,
            start=sudachi_token.begin(),
            end=sudachi_token.end(),
            surface=sudachi_token.surface(),
            base_form=sudachi_token.dictionary_form(),
            normalized_form=sudachi_token.normalized_form(),
            upos="" if word is None else word.upos,
            xpos=SUDACHI_TAG_SEPARATOR.join(sudachi_token.part_of_speech()),
            head=head,
            relation="" if word is None else word.deprel,
            is_split=False,
        )
        check_surface(token, segment)
        tokens.append(token)
    return tokens


class EnglishAnalyzer:
    """Stanza's analysis of an English segment, with the verb hint for verbs.

    Parameters
    ----------
    stanza_dir
        The folder of Stanza's models (data/raw/stanza).
    has_verb_hint
        Whether each segment of a verb synset gets the verb hint: True
        for PWN, whose verb definitions begin with the bare verb; False
        for Wiktionary, whose verb definitions already begin with "To".
    is_on_gpu
        Whether Stanza runs on the GPU (CUDA) instead of the CPU.
    """

    def __init__(
        self, stanza_dir: Path, *, has_verb_hint: bool, is_on_gpu: bool
    ) -> None:
        check_device(is_on_gpu=is_on_gpu)
        self._has_verb_hint = has_verb_hint
        self._stanza = stanza.Pipeline(
            "en",
            dir=str(stanza_dir),
            processors="tokenize,mwt,pos,lemma,depparse",
            tokenize_no_ssplit=True,
            use_gpu=is_on_gpu,
            download_method=None,
            logging_level="WARN",
        )

    def analyze(self, segments: Sequence[Segment], events: list[Event]) -> list[Token]:
        """Analyze a batch of segments.

        Parameters
        ----------
        segments
            The segments, in order.
        events
            Events to add to: VERB_HINTS, TOKENS_ATTACHED_TO_HINT,
            MULTI_WORD_TOKEN_SPLITS, MISSING_LEMMAS and
            MISSING_LANGUAGE_TAGS.

        Returns
        -------
        list[Token]
            The tokens of every segment, in segment order and then by
            position, without the verb hint.

        Raises
        ------
        ValueError
            If Stanza returns another number of sentences than segments.
        """
        texts = []
        for segment in segments:
            hint = VERB_HINT if self._takes_verb_hint(segment) else ""
            texts.append(hint + segment.segment)
        document = self._stanza(SEGMENT_SEPARATOR.join(texts))
        if len(document.sentences) != len(segments):
            message = (
                f"Stanza gave {len(document.sentences)} sentences for {len(segments)}"
            )
            raise ValueError(message)
        tokens: list[Token] = []
        text_start = 0
        for segment, text, sentence in zip(
            segments, texts, document.sentences, strict=True
        ):
            words = _read_words(sentence, segment, text_start, events)
            if self._takes_verb_hint(segment):
                words = _remove_verb_hint(segment, words, events)
            tokens.extend(_make_english_tokens(segment, words))
            text_start += len(text) + len(SEGMENT_SEPARATOR)
        return tokens

    def _takes_verb_hint(self, segment: Segment) -> bool:
        """Tell whether a segment is given to Stanza with the verb hint."""
        return self._has_verb_hint and segment.synset.endswith("-v")


def _read_words(
    sentence: Any, segment: Segment, text_start: int, events: list[Event]
) -> list[dict[str, Any]]:
    """Read a sentence's words with offsets in its own text and 0-based heads."""
    words = []
    for token in sentence.tokens:
        offsets, is_split = _find_word_offsets(token, segment, events)
        for word, (start, end) in zip(token.words, offsets, strict=True):
            words.append(
                {
                    "start": start - text_start,
                    "end": end - text_start,
                    "text": word.text,
                    "lemma": _read_lemma(word, segment, events),
                    "upos": word.upos,
                    "xpos": _read_language_tag(word, segment, events),
                    "head": word.head - 1 if word.head > 0 else None,
                    "relation": word.deprel,
                    "is_split": is_split,
                }
            )
    return words


def _read_lemma(word: Any, segment: Segment, events: list[Event]) -> str:
    """Return a Stanza word's lemma, or its text, counted, when it has none.

    A lemma that tokens.tsv cannot hold (Stanza writes the lemma of ″ as a
    double quote) is replaced by the text too, and counted apart.
    """
    if not word.lemma:
        events.append(Event(segment.synset, segment.segment_index, MISSING_LEMMAS))
        return str(word.text)
    lemma = str(word.lemma)
    if TSV_FORBIDDEN_CHARACTER.search(lemma) is not None:
        event = Event(segment.synset, segment.segment_index, UNSTORABLE_LEMMAS)
        events.append(event)
        return str(word.text)
    return lemma


def _read_language_tag(word: Any, segment: Segment, events: list[Event]) -> str:
    """Return a Stanza word's PTB tag, or "", counted, when it has none."""
    if word.xpos:
        return str(word.xpos)
    events.append(Event(segment.synset, segment.segment_index, MISSING_LANGUAGE_TAGS))
    return ""


def _is_content_word(word: Any) -> bool:
    """Tell whether step 1 of §4 makes a Stanza word a content token."""
    is_pronoun_noun = word.upos == PRONOUN_UPOS and word.xpos in ENGLISH_NOUN_TAGS
    return word.upos in OPEN_CLASSES or is_pronoun_noun


def _find_word_offsets(
    token: Any, segment: Segment, events: list[Event]
) -> tuple[list[tuple[int, int]], bool]:
    """Return each word's offsets, and whether they come from splitting the text.

    A word of a multi-word token without offsets gets them by cutting the
    token's text into the words' lengths. That is right only when the
    words spell the text one after the other and at most one of them can
    be a content token; otherwise the run stops. Stanza 1.14 gives offsets
    whenever the words spell the text, so this is a guard that the
    definitions never reach.
    """
    if all(word.start_char is not None for word in token.words):
        offsets = [(word.start_char, word.end_char) for word in token.words]
        return offsets, False
    if "".join(word.text for word in token.words) != token.text:
        message = f"the words of {token.text!r} do not make up its text"
        raise ValueError(message)
    content_word_count = sum(_is_content_word(word) for word in token.words)
    if content_word_count > 1:
        message = f"two content words in the split token {token.text!r}"
        raise ValueError(message)
    for _word in token.words:
        name = MULTI_WORD_TOKEN_SPLITS
        events.append(Event(segment.synset, segment.segment_index, name))
    offsets = []
    start = token.start_char
    for word in token.words:
        offsets.append((start, start + len(word.text)))
        start += len(word.text)
    return offsets, True


def _remove_verb_hint(
    segment: Segment, words: list[dict[str, Any]], events: list[Event]
) -> list[dict[str, Any]]:
    """Take the hint "to " out of a verb segment's words and shift the rest back.

    A word attached to the hint takes the hint's head and relation; when
    the hint is the root, such a word becomes a root too.
    """
    hint = words[0]
    is_aligned = hint["text"].lower() == "to" and (hint["start"], hint["end"]) == (0, 2)
    if not is_aligned or any(word["start"] < len(VERB_HINT) for word in words[1:]):
        message = (
            f"{segment.synset} {segment.segment_index}: the verb hint is misaligned"
        )
        raise ValueError(message)
    events.append(Event(segment.synset, segment.segment_index, VERB_HINTS))
    kept = []
    for word in words[1:]:
        word = dict(word)
        if word["head"] == 0:
            name = TOKENS_ATTACHED_TO_HINT
            events.append(Event(segment.synset, segment.segment_index, name))
            word["head"] = hint["head"]
            word["relation"] = hint["relation"]
        if word["head"] is not None:
            word["head"] -= 1
        word["start"] -= len(VERB_HINT)
        word["end"] -= len(VERB_HINT)
        kept.append(word)
    return kept


def _make_english_tokens(segment: Segment, words: list[dict[str, Any]]) -> list[Token]:
    tokens = []
    for position, word in enumerate(words):
        token = Token(
            synset=segment.synset,
            segment_index=segment.segment_index,
            position=position,
            start=word["start"],
            end=word["end"],
            surface=word["text"],
            base_form=word["lemma"],
            normalized_form="",
            upos=word["upos"],
            xpos=word["xpos"],
            head=word["head"],
            relation=word["relation"],
            is_split=word["is_split"],
        )
        check_surface(token, segment)
        tokens.append(token)
    return tokens
