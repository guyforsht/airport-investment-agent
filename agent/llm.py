"""The model behind one small interface: any OpenAI-compatible endpoint.

Gemini, Groq and OpenRouter all accept the OpenAI chat-completions format, so changing
provider means changing three lines in .env, not the code.

List the models your key can use:  python -m agent.llm
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from ingest.common import PROJECT_ROOT

REQUIRED = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")


@dataclass
class Settings:
    base_url: str
    api_key: str
    model: str


def load_settings(require_model: bool = True) -> Settings:
    """Read the endpoint, key and model from .env. The key never appears in the code."""
    load_dotenv(PROJECT_ROOT / ".env")
    required = REQUIRED if require_model else REQUIRED[:2]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing {', '.join(missing)} in .env. Copy .env.example to .env and fill it in.")
    return Settings(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], os.getenv("LLM_MODEL", ""))


class LLM:
    """Sends the conversation and the tool schemas, and returns the model's next message."""

    def __init__(self, settings: Settings | None = None):
        settings = settings or load_settings()
        # max_retries: on a rate limit (HTTP 429) or a server error, the SDK waits and
        # tries again, waiting longer each time. The free tier hits rate limits often.
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=5, timeout=90)
        self.model = settings.model

    def complete(self, messages: list[dict], tools: list[dict], answer_only: bool = False) -> dict:
        """One model call. Returns the message as a plain dict, ready to append to the conversation.

        The whole message is kept, not only its text and tool calls: Gemini adds a
        signature to its tool calls and expects it back on the next call.
        answer_only: the model must answer in text and may not call a tool. The tools are still
        sent, because the conversation already holds tool calls. Gemini does not always obey it,
        so agent.py also adds a note to the conversation (ANSWER_NOW).
        """
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, temperature=0,
            tool_choice="none" if answer_only else "auto",
        )
        return response.choices[0].message.model_dump(exclude_none=True)


if __name__ == "__main__":
    settings = load_settings(require_model=False)
    client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
    for model in sorted(model.id for model in client.models.list()):
        print(model)
