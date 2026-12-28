"""Answers with citations, and a check that the citations exist."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from grl.data import Document
from grl.guard import NOTICE, fence, strip_instructions

REFUSAL = "The retrieved passages do not contain enough evidence to answer."
_CITATION = re.compile(r"\[(\d+)\]")


class GenerationError(Exception):
    """The language model failed."""


@dataclass(frozen=True)
class Answer:
    """A generated answer with the documents it cites.

    ``grounded`` is true when the text cites at least one passage and every citation points to
    a passage that was given. It says nothing about whether the claim matches the passage.
    """

    text: str
    cited: tuple[str, ...]
    grounded: bool


Message = dict[str, Any]


@dataclass(frozen=True)
class Reply:
    """One message of the model, with the tool calls it asks for and its token counts."""

    content: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    prompt_tokens: int = 0
    output_tokens: int = 0


class OllamaChat:
    """A local chat model through ``/api/chat``."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        *,
        url: str = "http://localhost:11434",
        client: httpx.Client | None = None,
    ) -> None:
        """Configure the model."""
        self._model = model
        self._url = url.rstrip("/")
        self._client = client or httpx.Client(timeout=600)

    def complete(self, system: str, user: str) -> str:
        """One answer without thinking tokens.

        Raises:
            GenerationError: If the server is unreachable or answers something unexpected.
        """
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.converse(messages).content

    def converse(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()) -> Reply:
        """The next message of a conversation; with ``tools`` it may ask to call one.

        Raises:
            GenerationError: If the server is unreachable or answers something unexpected.
        """
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": list(messages),
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        if tools:
            payload["tools"] = list(tools)
        try:
            response = self._client.post(f"{self._url}/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
            message = body["message"]
            return Reply(
                str(message.get("content", "")).strip(),
                tuple(message.get("tool_calls") or ()),
                int(body.get("prompt_eval_count", 0)),
                int(body.get("eval_count", 0)),
            )
        except (
            httpx.HTTPError,
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as error:
            raise GenerationError(f"generation with {self._model} failed: {error!r}") from error


SYSTEM = (
    "You answer scientific questions from numbered passages only. Cite every claim with the "
    "number of its passage in square brackets, for example [2]. If the passages do not answer "
    f'the question, reply exactly: "{REFUSAL}" Do not use outside knowledge. {NOTICE}'
)


def answer_question(question: str, passages: list[Document], chat: OllamaChat) -> Answer:
    """Ask ``chat`` to answer from ``passages`` and check what it cites."""
    if not passages:
        return Answer(REFUSAL, (), grounded=False)
    numbered = "\n".join(
        fence(n, strip_instructions(doc.full_text)[0]) for n, doc in enumerate(passages, start=1)
    )
    text = chat.complete(SYSTEM, f"Passages:\n{numbered}\n\nQuestion: {question}")
    numbers = [int(match) for match in _CITATION.findall(text)]
    valid = [n for n in numbers if 1 <= n <= len(passages)]
    cited = tuple(dict.fromkeys(passages[n - 1].id for n in valid))
    grounded = bool(numbers) and len(valid) == len(numbers)
    return Answer(text, cited, grounded=grounded)
