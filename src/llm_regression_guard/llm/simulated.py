"""Offline simulator: lets the whole pipeline run with no API key (demo, end-to-end tests).

It is a crude keyword model, NOT an LLM. Runs it produces are flagged ``simulated`` and are
never used as real metrics. To make prompt changes visible, it reads the category
definitions written in the system prompt (``- billing: ...`` lines) as extra keywords and
obeys a "maximum N words" summary instruction.
"""

import re

from pydantic import BaseModel

from llm_regression_guard.judge import JudgeVerdict
from llm_regression_guard.llm.base import LLMRequest, LLMResponse, T
from llm_regression_guard.schemas import Category, Classification

_BASE_KEYWORDS: dict[Category, set[str]] = {
    Category.BILLING: {
        "refund",
        "charged",
        "charge",
        "invoice",
        "payment",
        "price",
        "billing",
        "paid",
        "rembourser",
        "remboursement",
        "facture",
        "paiement",
        "prix",
        "tarif",
    },
    Category.TECHNICAL: {
        "error",
        "bug",
        "crash",
        "crashes",
        "slow",
        "loading",
        "broken",
        "export",
        "api",
        "sync",
        "fails",
        "erreur",
        "plante",
        "bloque",
        "lent",
        "marche",
    },
    Category.ACCOUNT: {
        "password",
        "login",
        "log",
        "2fa",
        "locked",
        "account",
        "username",
        "delete",
        "mot",
        "compte",
        "connexion",
        "connecter",
        "supprimer",
    },
    Category.GENERAL: set(),
}
_DEFINITION = re.compile(r"^\s*-\s*(billing|technical|account|general)\s*:\s*(.+)$", re.MULTILINE)
_MAX_WORDS = re.compile(r"maximum\s+(\w+)\s+words", re.IGNORECASE)
_NUMBERS = {"five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10, "twelve": 12}
_WORD = re.compile(r"[a-zà-ÿ0-9']+")
_EMAIL = re.compile(r"<email>\n(.*)\n</email>", re.DOTALL)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _keywords_from_prompt(system: str) -> dict[Category, set[str]]:
    keywords = {cat: set(words) for cat, words in _BASE_KEYWORDS.items()}
    for name, definition in _DEFINITION.findall(system):
        keywords[Category(name)] |= {w.rstrip("s") for w in _words(definition) if len(w) > 3}
    return keywords


def simulate_classification(system: str, email: str) -> Classification:
    keywords = _keywords_from_prompt(system)
    tokens = [w.rstrip("s") for w in _words(email)] + _words(email)
    scores = {cat: sum(t in kw for t in tokens) for cat, kw in keywords.items()}
    best = max(Category, key=lambda c: (scores[c], -list(Category).index(c)))
    category = best if scores[best] > 0 else Category.GENERAL

    first_sentence = re.split(r"(?<=[.!?])\s", email.strip().replace("\n", " "))[0]
    summary_words = first_sentence.split()
    if match := _MAX_WORDS.search(system):
        limit = _NUMBERS.get(match.group(1).lower()) or int(match.group(1))
        summary_words = summary_words[:limit]
    return Classification(category=category, summary=" ".join(summary_words) or "-")


def simulate_judgement(reference: str, candidate: str) -> JudgeVerdict:
    ref = {w for w in _words(reference) if len(w) > 3}
    cand = {w for w in _words(candidate) if len(w) > 3}
    recall = len(ref & cand) / len(ref) if ref else 0.0
    score = (
        5
        if recall >= 0.6
        else 4
        if recall >= 0.45
        else 3
        if recall >= 0.3
        else 2
        if recall >= 0.15
        else 1
    )
    return JudgeVerdict(explanation=f"Simulated: {recall:.0%} of reference keywords.", score=score)


class SimulatedLLMClient:
    """Deterministic ``LLMClient`` answering both classifier and judge requests."""

    async def complete(self, request: LLMRequest, output_type: type[T]) -> LLMResponse[T]:
        text = request.messages[-1].content
        result: BaseModel
        if output_type is JudgeVerdict:
            reference = text.split("<reference_summary>\n")[1].split("\n</reference_summary>")[0]
            candidate = text.split("<candidate_summary>\n")[1].split("\n</candidate_summary>")[0]
            result = simulate_judgement(reference, candidate)
        else:
            match = _EMAIL.search(text)
            result = simulate_classification(request.system, match.group(1) if match else text)
        chars = len(request.system) + sum(len(m.content) for m in request.messages)
        return LLMResponse(
            output=output_type.model_validate(result.model_dump()),
            model=request.model,
            input_tokens=chars // 4,
            output_tokens=len(result.model_dump_json()) // 4,
            latency_s=0.0,
        )
