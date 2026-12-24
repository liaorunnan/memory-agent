from __future__ import annotations

from types import SimpleNamespace

from memory_agent.embeddings import OpenAIEmbedder
from memory_agent.llm import OpenAIChatClient


class _FakeSdk:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.options: dict | None = None

    def with_options(self, **kwargs):
        self.options = kwargs
        return self

    @property
    def models(self):
        def _list():
            if self.fail:
                raise RuntimeError("gateway unavailable")
            return []

        return SimpleNamespace(list=_list)


def test_chat_client_warmup_uses_models_endpoint_and_swallows_errors() -> None:
    client = OpenAIChatClient(api_key="test-key", base_url="http://127.0.0.1:9/v1", model="m")
    ok_sdk = _FakeSdk()
    client._client = ok_sdk
    assert client.warmup() is True
    assert ok_sdk.options == {"timeout": 10.0, "max_retries": 0}

    bad_sdk = _FakeSdk(fail=True)
    client._client = bad_sdk
    assert client.warmup(timeout=3.0) is False
    assert bad_sdk.options == {"timeout": 3.0, "max_retries": 0}


def test_embedder_warmup_uses_models_endpoint_and_swallows_errors() -> None:
    embedder = OpenAIEmbedder(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
        model="e",
        dim=8,
    )
    ok_sdk = _FakeSdk()
    embedder._client = ok_sdk
    assert embedder.warmup() is True

    bad_sdk = _FakeSdk(fail=True)
    embedder._client = bad_sdk
    assert embedder.warmup() is False


def test_agent_warmup_calls_llm_and_embedder_and_ignores_failures(stack: SimpleNamespace) -> None:
    calls: list[str] = []

    def chat_warmup():
        calls.append("chat")
        return True

    def embed_warmup():
        calls.append("embed")
        raise RuntimeError("should be swallowed")

    class _WarmLLM:
        warmup = staticmethod(chat_warmup)

    stack.manager.embedder = SimpleNamespace(warmup=embed_warmup)
    from memory_agent.agent import MemoryAgent

    agent = MemoryAgent(stack.manager, _WarmLLM())  # type: ignore[arg-type]
    agent.warmup()
    assert calls == ["chat", "embed"]
