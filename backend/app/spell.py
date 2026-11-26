"""Correct unknown tokens before TF-IDF counts them.

A token is left alone when it is already an English word or a word that
occurs in ticket history. Otherwise SymSpell may replace it with a history
word within a short edit distance. Suggestions are history words only, so
"logn" can become "login" and cannot become the more common English word
"long". A new product name that is not a near-miss is left as typed.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from importlib.resources import files

from symspellpy import SymSpell, Verbosity

_TOKEN = re.compile(r"[a-z0-9]+")


def normalize_spelling_text(text: str) -> str:
    return text.lower().replace("'", "").replace("\u2019", "").replace("`", "")


class SpellCorrector:
    def __init__(self, symspell: SymSpell, corpus: set[str], english: set[str]) -> None:
        self._symspell = symspell
        self.corpus = corpus
        self.english = english

    @classmethod
    def fit(cls, texts: list[str]) -> "SpellCorrector":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(_TOKEN.findall(normalize_spelling_text(text)))
        symspell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        corpus: set[str] = set()
        for word, count in counts.items():
            if len(word) < 3 or word.isdigit():
                continue
            symspell.create_dictionary_entry(word, int(count))
            corpus.add(word)
        return cls(symspell, corpus, _english_words())

    def correct(self, text: str) -> str:
        corrected, _edits = self.rewrite(text)
        return corrected

    def rewrite(self, text: str) -> tuple[str, list[dict[str, str]]]:
        normalized = normalize_spelling_text(text)
        edits: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def replace(match: re.Match[str]) -> str:
            word = match.group(0)
            fixed = self.correct_token(word)
            if fixed != word and (word, fixed) not in seen:
                seen.add((word, fixed))
                edits.append({"from": word, "to": fixed})
            return fixed

        return _TOKEN.sub(replace, normalized), edits

    def correct_token(self, word: str) -> str:
        if word in self.corpus or word in self.english or any(character.isdigit() for character in word):
            return word
        limit = _max_distance(word)
        if limit == 0 or not self.corpus:
            return word
        hits = self._symspell.lookup(word, Verbosity.CLOSEST, max_edit_distance=limit)
        if not hits:
            return word
        best = min(hits, key=lambda hit: (hit.distance, -hit.count))
        if best.distance <= 0 or best.term == word or best.term not in self.corpus:
            return word
        return best.term


@lru_cache(maxsize=1)
def _english_words() -> set[str]:
    dictionary = files("symspellpy").joinpath("frequency_dictionary_en_82_765.txt")
    words: set[str] = set()
    for line in dictionary.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        word = line.split()[0].lower()
        words.add(word)
        stripped = word.replace("'", "")
        if stripped != word:
            words.add(stripped)
    return words


def _max_distance(word: str) -> int:
    # Short tokens have too many neighbors at distance 2 ("eml" -> a random word).
    length = len(word)
    if length >= 5:
        return 2
    if length >= 3:
        return 1
    return 0
