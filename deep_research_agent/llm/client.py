from abc import ABC, abstractmethod

from deep_research_agent.config import Settings


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, prompt: str) -> str:
        raise NotImplementedError


class OfflineLLM(LLMClient):
    """Deterministic fallback for demos without API keys."""

    def complete(self, system: str, prompt: str) -> str:
        prompt_lower = prompt.lower()
        if "decompose" in prompt_lower or "planner" in system.lower():
            return (
                "1. Map the main entities and definitions.\n"
                "2. Identify causal factors and supporting evidence.\n"
                "3. Compare competing explanations or alternatives.\n"
                "4. Verify claims against retrieved sources.\n"
                "5. Synthesize implications and confidence."
            )
        if "critique" in system.lower():
            return (
                "Check whether every major claim cites retrieved evidence. "
                "Flag missing counterarguments, stale sources, and causal leaps."
            )
        return (
            "Synthesize the retrieved evidence into a concise report. Highlight "
            "what is supported, what is uncertain, and what should be verified next."
        )


class OpenAILLM(LLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def complete(self, system: str, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider.lower() == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when provider is openai.")
        return OpenAILLM(settings.openai_api_key, settings.openai_model)
    return OfflineLLM()
