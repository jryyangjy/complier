"""Optional OpenAI Responses adapter for the scoped VLA strategy planner.

The compiler agent owns legality, compilation, numerical checks and adoption.
This adapter only returns a text proposal; ai_strategy.parse_plan applies the
ai-vla scope mask before the compiler can execute it.
"""
from __future__ import annotations

import os


class OpenAIResponsesPlanner:
    name = "openai_responses"

    def __init__(self, model: str):
        if not model:
            raise ValueError("FLOWSPEC_LLM_MODEL must name an available model")
        from openai import OpenAI

        self.model = model
        self.client = OpenAI()

    def __call__(self, prompt: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
        )
        output_text = getattr(response, "output_text", None)
        if output_text:
            return output_text
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", None) == "output_text":
                    text = getattr(content, "text", None)
                    if text:
                        return text
        raise RuntimeError("OpenAI Responses returned no output_text")


def planner_from_env():
    """Return the configured planner, or None for the structural-only agent.

    Opt in with FLOWSPEC_AGENT_PLANNER=openai, OPENAI_API_KEY, and
    FLOWSPEC_LLM_MODEL. No model name or API credential is hard-coded.
    """
    backend = os.environ.get("FLOWSPEC_AGENT_PLANNER", "structural").strip().lower()
    if backend in ("", "none", "structural"):
        return None
    if backend not in ("openai", "openai_responses"):
        raise ValueError(f"unsupported FLOWSPEC_AGENT_PLANNER={backend!r}")
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    model = os.environ.get("FLOWSPEC_LLM_MODEL", "").strip()
    if not model:
        return None
    return OpenAIResponsesPlanner(model)


__all__ = ["OpenAIResponsesPlanner", "planner_from_env"]
