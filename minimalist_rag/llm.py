"""Chat model clients: OpenAI for real use, an offline stand-in so the app runs without a key."""

from __future__ import annotations

import re
from typing import Protocol


class ChatLLM(Protocol):
    def complete(self, system: str, messages: list[dict]) -> str: ...


class OpenAIChat:
    def __init__(self, client, model: str = "gpt-4o", temperature: float = 0.4) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature

    def complete(self, system: str, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, *messages],
        )
        return response.choices[0].message.content or ""


class OfflineLLM:
    """Template replies that follow the tagged move format.

    Not a tutor: it exists so the interface, retrieval and logging can be demonstrated and
    tested without an API key. It reads the STATE block the tutor writes into the system prompt.
    """

    def complete(self, system: str, messages: list[dict]) -> str:
        step = re.search(r"CURRENT STEP: (\d+)\. (.+)", system)
        passage = re.search(r"\[P1\] \((.+?), p\. (\d+)\)", system)
        if "OFF_TOPIC: yes" in system:
            return ("[USER-AGENCY] That's an interesting thought, and we can come back to it.\n"
                    f"[INITIATING] For now, let's return to step {step.group(1) if step else 1}: "
                    f"{step.group(2).lower() if step else 'selecting main ideas'} What are you working on there?")
        where = f"page {passage.group(2)} of {passage.group(1)}" if passage else "your sources"
        return ("[ENCOURAGEMENT] You're working through this step by step.\n"
                f"[FOLLOW-UP] Have another look at {where}. Which sentence there best supports what you "
                "just said, and why did you choose it?")
