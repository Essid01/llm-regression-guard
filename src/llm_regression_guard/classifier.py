"""The feature under test: classify a support e-mail and summarise it in one sentence."""

from llm_regression_guard.llm.base import ChatMessage, LLMClient, LLMRequest, LLMResponse
from llm_regression_guard.prompts import PromptConfig
from llm_regression_guard.schemas import Classification


def format_email(email: str) -> str:
    """Wrap the e-mail in tags so the model treats it as data, not as instructions."""
    # Neutralise a closing tag inside the e-mail so it cannot "escape" the data block.
    safe = email.replace("</email>", "</ email>")
    return f"<email>\n{safe}\n</email>"


def build_request(prompt: PromptConfig, email: str, model: str) -> LLMRequest:
    """Few-shot examples become user/assistant turns, followed by the real e-mail."""
    messages: list[ChatMessage] = []
    for example in prompt.few_shot:
        answer = Classification(category=example.category, summary=example.summary)
        messages.append(ChatMessage("user", format_email(example.email)))
        messages.append(ChatMessage("assistant", answer.model_dump_json()))
    messages.append(ChatMessage("user", format_email(email)))
    return LLMRequest(
        model=model,
        system=prompt.system_prompt,
        messages=tuple(messages),
        max_tokens=prompt.params.max_tokens,
        effort=prompt.params.effort,
    )


async def classify_email(
    client: LLMClient, prompt: PromptConfig, email: str, model: str
) -> LLMResponse[Classification]:
    """Classify one e-mail. Raises ``LLMError`` on failure."""
    return await client.complete(build_request(prompt, email, model), Classification)
