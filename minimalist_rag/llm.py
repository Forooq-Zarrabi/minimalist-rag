"""Chat model clients: OpenAI for real use, an offline stand-in so the app runs without a key."""

from __future__ import annotations

import re
from typing import Protocol


class ChatLLM(Protocol):
    def complete(self, system: str, messages: list[dict]) -> str: ...


def accepts_temperature(model: str) -> bool:
    """GPT-5-family and o-series reasoning models reject a custom temperature; GPT-4-family accept it."""
    return model.startswith(("gpt-4", "gpt-3.5", "chatgpt-4o"))


class OpenAIChat:
    def __init__(self, client, model: str = "gpt-5.1", temperature: float | None = None) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature

    def complete(self, system: str, messages: list[dict]) -> str:
        kwargs = {}
        if self.temperature is not None and accepts_temperature(self.model):
            kwargs["temperature"] = self.temperature
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, *messages],
            **kwargs,
        )
        return response.choices[0].message.content or ""


class OfflineLLM:
    """Template replies so the interface, retrieval and logging can be demonstrated and tested
    without an API key. Not a tutor. It reads the STATE block the tutor writes into the system prompt,
    and annotates moves only when the prompt asks for annotations (Minimalist)."""

    def complete(self, system: str, messages: list[dict]) -> str:
        annotated = "#Annotation Format" in system
        step = re.search(r"CURRENT STEP: (\d+)\. (.+)", system)
        passage = re.search(r"\[P1\] \((.+?), p\. (\d+)\)", system)
        tag = (lambda t: f"[{t}] ") if annotated else (lambda t: "")
        if re.search(r"^OFF_TOPIC: yes$", system, re.MULTILINE):
            goal = step.group(2).rstrip(".").lower() if step else "identify the main ideas in each source"
            return f"{tag('EE')}Thanks for sharing that. Right now the goal is to {goal}. " \
                   "What have you found so far for this step?"
        where = f"page {passage.group(2)} of {passage.group(1)}" if passage else "your sources"
        return f"{tag('F-I')}You're working through this carefully. Have another look at {where}: " \
               "which sentence there best supports what you just said, and why?"
