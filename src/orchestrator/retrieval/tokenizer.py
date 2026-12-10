"""Bilingual (DE/EN) tokenizer for logistics and legal text.

Design goals
------------
* German compounds (``Zollabfertigungsfrist``) are emitted *and* split into their
  constituents (``zoll``, ``abfertigung``, ``frist``) so that a query for
  "Frist" still hits a clause that only contains the compound.
* Umlauts are folded (``ü -> ue``, ``ß -> ss``) so ``Kühlkette`` and
  ``Kuehlkette`` share an index entry.
* Abbreviations (``z.B.``, ``ggf.``, ``e.g.``), decimals (``2,5``), thousands
  separators (``10.000``) and hyphenated compounds survive tokenisation.
* Light, rule-based suffix stripping keeps the index small without a heavyweight
  lemmatiser dependency.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

_FOLD_TABLE = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})

ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "z.b.", "u.a.", "d.h.", "bzw.", "ggf.", "gem.", "inkl.", "zzgl.", "nr.", "abs.",
        "ca.", "vgl.", "usw.", "e.g.", "i.e.", "etc.", "approx.", "no.", "art.", "incl.",
    }
)  # fmt: skip

STOPWORDS: frozenset[str] = frozenset(
    {
        # German
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "eines", "einem",
        "einen", "und", "oder", "aber", "ist", "sind", "wird", "werden", "wurde", "mit",
        "von", "vom", "zu", "zum", "zur", "im", "in", "an", "am", "auf", "fuer", "bei",
        "nach", "aus", "als", "auch", "es", "sie", "er", "wir", "ihr", "nicht", "kein",
        "keine", "dass", "so", "wie", "bis", "durch", "ueber", "unter", "vor", "muss",
        "darf", "soll", "kann", "hat", "haben", "sich", "nur", "noch", "alle", "jede",
        # English
        "the", "a", "and", "or", "but", "is", "are", "was", "were", "be", "been",
        "of", "to", "on", "at", "for", "by", "with", "from", "as", "it", "its",
        "this", "that", "these", "those", "must", "shall", "may", "can", "has", "have",
        "not", "no", "any", "all", "each", "if", "than", "then", "into", "within", "per",
    }
)  # fmt: skip

# Constituent lexicon for decompounding (folded spelling). Kept domain-focused:
# a short, curated list beats a generic dictionary for precision on legal text.
COMPOUND_LEXICON: frozenset[str] = frozenset(
    {
        "kuehl", "kette", "ketten", "ueberwachung", "vertrag", "zoll", "abfertigung", "frist",
        "liefer", "lieferung", "richtlinie", "haftung", "ausschluss", "klausel", "gefahr",
        "gut", "gueter", "transport", "lager", "temperatur", "sendung", "versand", "spediteur",
        "rechnung", "gutschrift", "freigabe", "daten", "schutz", "verarbeitung", "auftrag",
        "eskalation", "pruefung", "fahrzeug", "dienst", "leistung", "vereinbarung", "strafe",
        "verzug", "termin", "fenster", "anlieferung", "rampe", "slot", "ware", "waren",
        "eingang", "ausgang", "sensor", "protokoll", "export", "import", "kontrolle",
        "genehmigung", "pflicht", "nachweis", "zertifikat", "aussen", "handel", "wirtschaft",
        "gesetz", "sorgfalt", "kunde", "kunden", "betrag", "grenze", "wert", "schwelle",
        "lauf", "zeit", "ersatz", "fracht", "fuehrer", "umleitung", "ausfall", "risiko",
        "meldung", "stelle", "beauftragte", "speicherung", "ort", "standort", "zentrum",
        "netz", "werk", "arzneimittel", "impf", "stoff", "batterie", "lithium", "notfall",
        "plan", "zustellung", "verlust", "schaden", "ersatzteil", "teil", "kosten", "preis",
        "sperre", "hold", "inspektion", "beschau", "anmeldung", "erklaerung", "doppel",
        "verwendung", "zweck", "kapazitaet", "buchung", "dock", "hafen", "bahn", "strasse",
        "luft", "see", "unterbrechung", "wiederherstellung", "betrieb", "kontinuitaet",
        "management", "system", "tracking", "status", "einfuhr", "ausfuhr", "umsatz", "steuer",
        "vorsteuer", "abzug", "lieferkette", "sorgfaltspflicht", "menschen", "recht", "rechte",
        "umwelt", "bericht", "berichts", "audit", "nachhaltigkeit", "verpackung", "etikett",
        "kennzeichnung", "palette", "container", "anhaenger", "kuehlung", "tief", "frische",
        "eigentum", "uebergang", "befoerderung", "zulieferer", "lieferant", "lieferanten", "gefahren", "versicherung", "police", "deckung", "summe",
    }
)  # fmt: skip

# German linking morphemes ("Fugenelemente") tried between constituents.
_LINKERS: tuple[str, ...] = ("", "s", "es", "n", "en", "er", "e")
_MIN_PART = 3

_TOKEN_RE = re.compile(
    r"""
    (?P<abbr>\b(?:[a-zäöüß]{1,6}\.){1,3}(?![a-zäöüß]))  # z.b. / e.g. / ggf.
    | (?P<number>\d+(?:[.,]\d+)*)                       # 10.000 / 2,5 / 3.75
    | (?P<word>[a-zäöüß0-9]+(?:[-'’][a-zäöüß0-9]+)*)   # words, hyphen/apostrophe joined
    """,
    re.VERBOSE,
)


def fold(text: str) -> str:
    """Lower-case, NFC-normalise and fold German umlauts/eszett to ASCII digraphs."""
    return unicodedata.normalize("NFC", text).lower().translate(_FOLD_TABLE)


@lru_cache(maxsize=20_000)
def stem(token: str) -> str:
    """Conservative suffix stripping that works acceptably for both languages.

    Only strips when at least four characters remain, so short domain codes
    (``adr``, ``gdp``, ``un3480``) are never mangled.
    """
    if token.isdigit() or len(token) <= 4:
        return token
    for suffix in ("ungen", "ung", "ings", "ing", "heit", "keit", "ies", "ed", "en",
                   "er", "es", "e", "s", "n"):  # fmt: skip
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


@lru_cache(maxsize=20_000)
def decompound(word: str) -> tuple[str, ...]:
    """Split a folded German compound into lexicon constituents.

    Dynamic programming over split points; each segment must be a lexicon entry,
    optionally followed by a linking morpheme. Among valid segmentations the one
    with the fewest parts wins (prefers ``lieferkette`` over ``liefer+kette``),
    which is the standard longest-match heuristic. Returns ``()`` if the word
    cannot be fully covered.
    """
    n = len(word)
    if n < 2 * _MIN_PART:
        return ()
    best: list[tuple[str, ...] | None] = [None] * (n + 1)
    best[0] = ()
    for i in range(n):
        current = best[i]
        if current is None:
            continue
        for j in range(i + _MIN_PART, n + 1):
            piece = word[i:j]
            for linker in _LINKERS:
                if linker and not piece.endswith(linker):
                    continue
                core = piece[: len(piece) - len(linker)] if linker else piece
                if len(core) >= _MIN_PART and core in COMPOUND_LEXICON:
                    candidate = (*current, core)
                    existing = best[j]
                    if existing is None or len(candidate) < len(existing):
                        best[j] = candidate
                    break
    result = best[n]
    if result is None or len(result) < 2:
        return ()
    return result


@dataclass(frozen=True)
class TokenizerConfig:
    """Feature switches (used by ablations and the hyper-parameter optimiser)."""

    remove_stopwords: bool = True
    apply_stemming: bool = True
    decompound: bool = True
    keep_compound: bool = True


@dataclass
class BilingualTokenizer:
    """Tokenizer producing index terms for sparse retrieval and feature extraction."""

    config: TokenizerConfig = field(default_factory=TokenizerConfig)

    def raw_tokens(self, text: str) -> list[str]:
        """Surface tokens after folding, before stop-word removal and stemming."""
        tokens: list[str] = []
        for match in _TOKEN_RE.finditer(text.lower()):
            kind = match.lastgroup
            value = match.group(0)
            if kind == "abbr":
                if value in ABBREVIATIONS:
                    tokens.append(fold(value))
                else:
                    tokens.extend(fold(p) for p in value.split(".") if p)
            elif kind == "number":
                tokens.append(value)
            else:
                tokens.extend(self._split_word(fold(value)))
        return tokens

    @staticmethod
    def _split_word(word: str) -> list[str]:
        word = word.replace("’", "'")
        if "'" in word:
            head, _, tail = word.partition("'")
            # carrier's -> carrier ; don't -> don + t is noise, keep head only
            word = head if tail in {"s", "t", "re", "ll", "ve", "d"} else head + tail
        if "-" in word:
            parts = [p for p in word.split("-") if p]
            return [*parts, "".join(parts)] if len(parts) > 1 else parts
        return [word]

    def tokenize(self, text: str) -> list[str]:
        """Index terms: folded, stop-word filtered, stemmed, with compound parts appended."""
        cfg = self.config
        out: list[str] = []
        for token in self.raw_tokens(text):
            if cfg.remove_stopwords and token in STOPWORDS:
                continue
            parts = decompound(token) if cfg.decompound and token.isalpha() else ()
            if parts:
                if cfg.keep_compound:
                    out.append(stem(token) if cfg.apply_stemming else token)
                out.extend(stem(p) if cfg.apply_stemming else p for p in parts)
            else:
                out.append(stem(token) if cfg.apply_stemming else token)
        return out

    def compound_density(self, text: str) -> float:
        """Share of alphabetic tokens that are decomposable German compounds."""
        words = [t for t in self.raw_tokens(text) if t.isalpha()]
        if not words:
            return 0.0
        return sum(1 for w in words if decompound(w)) / len(words)
