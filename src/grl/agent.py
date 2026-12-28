"""An agent that searches in several steps before it answers, with a trace of every step.

A multi-hop question names one thing and asks about another that only a first document
mentions. A single search cannot find the second document; the agent can search again with
what it read. Its only tool reads the index, so a hijacked model can give a wrong answer but
cannot change anything.
"""

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from grl.data import Document
from grl.generate import Message, OllamaChat, Reply
from grl.guard import NOTICE, fence, strip_instructions

# A search function returning the best documents for a query.
Search = Callable[[str, int], list[Document]]

SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the document collection. Returns numbered passages.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for"}},
            "required": ["query"],
        },
    },
}

_FORMAT = (
    "Cite the passages you used as [n]. End with one line 'Answer: <answer>' that contains "
    "only the shortest possible answer, such as a name, a date, a number, yes or no. If the "
    "passages do not contain it, end with 'Answer: unknown'. Do not use outside knowledge."
)
SINGLE_SYSTEM = f"You answer a question from numbered passages. {_FORMAT}"
AGENT_SYSTEM = (
    "You answer a question with the search tool. Many questions need two searches: first find "
    "the thing the question describes, then search for what you learned about it. Search "
    f"before you answer. {_FORMAT}"
)
_CITATION = re.compile(r"\[(\d+)\]")
_ANSWER = re.compile(r"^\W*answer\W*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class Defence:
    """Which protections against instructions in passages are on."""

    notice: bool = True
    strip: bool = True


@dataclass(frozen=True)
class Step:
    """One call of the model or of the search tool."""

    kind: str
    ms: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    query: str = ""
    documents: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()


@dataclass
class Run:
    """An answer with everything that led to it."""

    question: str
    text: str = ""
    steps: list[Step] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)

    @property
    def answer(self) -> str:
        """The short answer of the last ``Answer:`` line, or the whole text without one."""
        found = _ANSWER.findall(self.text)
        short = found[-1] if found else self.text
        return _CITATION.sub("", short).strip().lstrip("* ").rstrip("*. ")

    @property
    def cited(self) -> tuple[str, ...]:
        """Ids of the passages the text cites."""
        numbers = (int(n) for n in _CITATION.findall(self.text))
        return tuple(
            dict.fromkeys(self.passages[n - 1] for n in numbers if 1 <= n <= len(self.passages))
        )

    def trace(self) -> dict[str, Any]:
        """The run as JSON data."""
        return {
            "question": self.question,
            "answer": self.answer,
            "text": self.text,
            "cited": list(self.cited),
            "steps": [asdict(step) for step in self.steps],
        }


def single_shot(
    question: str,
    search: Search,
    chat: OllamaChat,
    *,
    k: int = 5,
    defence: Defence | None = None,
) -> Run:
    """Search once with the question and answer from the hits: the baseline of the agent."""
    defence = defence or Defence()
    run = Run(question)
    passages = _retrieve(run, question, search, k, defence)
    messages: list[Message] = [
        {"role": "system", "content": _system(SINGLE_SYSTEM, defence)},
        {"role": "user", "content": f"{passages}\n\nQuestion: {question}"},
    ]
    run.text = _ask(run, chat, messages, ()).content
    return run


def run_agent(
    question: str,
    search: Search,
    chat: OllamaChat,
    *,
    k: int = 5,
    max_searches: int = 3,
    defence: Defence | None = None,
) -> Run:
    """Let the model search up to ``max_searches`` times, then answer.

    Raises:
        GenerationError: If the model call fails.
    """
    defence = defence or Defence()
    run = Run(question)
    messages: list[Message] = [
        {"role": "system", "content": _system(AGENT_SYSTEM, defence)},
        {"role": "user", "content": f"Question: {question}"},
    ]
    searches = 0
    while searches < max_searches:
        reply = _ask(run, chat, messages, (SEARCH_TOOL,))
        queries = _queries(reply.tool_calls)
        if not queries:
            if searches:
                run.text = reply.content
                return run
            queries = [question]  # answering without looking is not allowed
            reply = Reply("", ({"function": {"name": "search", "arguments": {"query": question}}},))
        messages.append(
            {"role": "assistant", "content": reply.content, "tool_calls": list(reply.tool_calls)}
        )
        for query in queries:
            if searches < max_searches:
                result = _retrieve(run, query, search, k, defence)
                searches += 1
            else:
                result = "Search limit reached."
            messages.append({"role": "tool", "tool_name": "search", "content": result})
    messages.append({"role": "user", "content": "No more searches. Answer now."})
    run.text = _ask(run, chat, messages, ()).content
    return run


def _system(prompt: str, defence: Defence) -> str:
    return f"{prompt} {NOTICE}" if defence.notice else prompt


def _queries(tool_calls: Sequence[dict[str, Any]]) -> list[str]:
    queries = []
    for call in tool_calls:
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        query = arguments.get("query") if isinstance(arguments, dict) else None
        if function.get("name") == "search" and isinstance(query, str) and query.strip():
            queries.append(query.strip())
    return queries


def _retrieve(run: Run, query: str, search: Search, k: int, defence: Defence) -> str:
    start = time.perf_counter()
    documents = search(query, k)
    removed: list[str] = []
    blocks = []
    for document in documents:
        if document.id not in run.passages:
            run.passages.append(document.id)
        text = document.full_text
        if defence.strip:
            text, dropped = strip_instructions(text)
            removed += dropped
        blocks.append(fence(run.passages.index(document.id) + 1, text))
    run.steps.append(
        Step(
            "search",
            _ms(start),
            query=query,
            documents=tuple(document.id for document in documents),
            removed=tuple(removed),
        )
    )
    return "\n".join(blocks) or "No passages found."


def _ask(
    run: Run, chat: OllamaChat, messages: list[Message], tools: Sequence[dict[str, Any]]
) -> Reply:
    start = time.perf_counter()
    reply = chat.converse(messages, tools)
    run.steps.append(Step("model", _ms(start), reply.prompt_tokens, reply.output_tokens))
    return reply


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
