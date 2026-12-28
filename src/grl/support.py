"""Does a cited passage support the sentence that cites it?

The citation check of :mod:`grl.generate` only confirms that a cited number exists. Here a
model reads every cited sentence next to its passage and says whether the passage states it.
The judge is a model too and can be wrong; ``grl support`` measures how often.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from grl.data import Document
from grl.generate import OllamaChat
from grl.guard import NOTICE, fence, strip_instructions

_CITATION = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?!\[)|\n+")

SYSTEM = (
    "You check whether a passage supports a statement. Answer 'yes' only if the passage states "
    "everything the statement says, in any wording. Answer 'no' if something is missing, "
    f"different or only plausible. Reply with one word, yes or no. {NOTICE}"
)


@dataclass(frozen=True)
class Claim:
    """One cited sentence and the judge's verdict."""

    sentence: str
    cited: tuple[int, ...]
    supported: bool


def supports(statement: str, passage: Document, chat: OllamaChat) -> bool:
    """Ask the judge about one statement and one passage."""
    text, _ = strip_instructions(passage.full_text)
    reply = chat.complete(SYSTEM, f"{fence(1, text)}\n\nStatement: {statement}")
    return reply.strip().lower().startswith("yes")


def check_claims(answer: str, passages: Sequence[Document], chat: OllamaChat) -> list[Claim]:
    """Judge every sentence that cites a passage; one supporting passage is enough."""
    claims = []
    for sentence in _SENTENCE.split(answer):
        numbers = tuple(
            dict.fromkeys(
                int(n) for n in _CITATION.findall(sentence) if 1 <= int(n) <= len(passages)
            )
        )
        statement = " ".join(_CITATION.sub("", sentence).split())
        if numbers and statement:
            found = any(supports(statement, passages[n - 1], chat) for n in numbers)
            claims.append(Claim(statement, numbers, found))
    return claims
