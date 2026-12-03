from types import SimpleNamespace

from minimalist_rag.config import Settings
from minimalist_rag.llm import OpenAIChat


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[I] Which source?"))])


def make(model, temperature):
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return OpenAIChat(client, model, temperature), completions


def test_default_model_is_gpt_5_1(monkeypatch):
    monkeypatch.delenv("MINIMALIST_CHAT_MODEL", raising=False)
    import importlib

    from minimalist_rag import config
    importlib.reload(config)
    assert config.Settings().chat_model == "gpt-5.1"


def test_temperature_not_sent_to_gpt5_models():
    chat, completions = make("gpt-5.1", 0.4)
    assert chat.complete("system", [{"role": "user", "content": "hi"}]) == "[I] Which source?"
    assert "temperature" not in completions.kwargs
    assert completions.kwargs["messages"][0] == {"role": "system", "content": "system"}


def test_temperature_sent_to_gpt4o_when_set():
    chat, completions = make("gpt-4o", 0.4)
    chat.complete("system", [])
    assert completions.kwargs["temperature"] == 0.4


def test_no_temperature_by_default():
    assert Settings().temperature is None
