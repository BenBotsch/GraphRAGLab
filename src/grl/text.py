"""Tokenising shared by BM25 and the entity extractor."""

import re
import threading
import unicodedata

import Stemmer

# Function words carry no topic; the list is short on purpose, BM25 weights the rest by rarity.
STOPWORDS = frozenset(
    [
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "his",
        "how",
        "however",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "our",
        "over",
        "per",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "up",
        "use",
        "used",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "will",
        "with",
        "within",
        "without",
        "would",
    ]
)

# Letters and digits, accented and non-Latin ones too, with hyphens inside; the underscore
# separates. Combining marks are not letters, so scripts that need them are still split.
_TOKEN = re.compile(r"[^\W_](?:(?:[^\W_]|-)*[^\W_])?")
# A stemmer keeps state and must not be shared: the API searches in several threads.
_LOCAL = threading.local()


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens; hyphenated words such as ``t-cell`` stay together."""
    # Composed form first: a combining accent is not a letter and would split its word.
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


def content_tokens(text: str) -> list[str]:
    """Tokens without stop words."""
    return [token for token in tokenize(text) if token not in STOPWORDS]


def stemmed_tokens(text: str) -> list[str]:
    """Content tokens reduced to their English stem, the terms of BM25."""
    stemmer = getattr(_LOCAL, "stemmer", None)
    if stemmer is None:
        stemmer = _LOCAL.stemmer = Stemmer.Stemmer("english")
    stems: list[str] = stemmer.stemWords(content_tokens(text))
    return stems
