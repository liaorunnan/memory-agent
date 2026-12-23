from __future__ import annotations

from typing import Protocol, runtime_checkable

from openai import OpenAI

from .exceptions import EmbeddingError


@runtime_checkable
class Embedder(Protocol):
    """文本向量化接口。"""

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """OpenAI 兼容 embeddings 接口客户端。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        dim: int,
        send_dimensions: bool = True,
        timeout: float = 60.0,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not api_key:
            raise EmbeddingError("缺少向量化 API Key：请配置 EMBEDDING_API_KEY 或 LLM_API_KEY")
        if dim <= 0:
            raise EmbeddingError("EMBEDDING_DIM 必须大于 0")
        client_kwargs: dict = {
            "api_key": api_key,
            "base_url": base_url,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if extra_headers:
            client_kwargs["default_headers"] = dict(extra_headers)
        self._client = OpenAI(**client_kwargs)
        self.model = model
        self._dim = int(dim)
        self.send_dimensions = send_dimensions

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        inputs = [text if text.strip() else " " for text in texts]
        kwargs: dict = {"model": self.model, "input": inputs}
        if self.send_dimensions:
            kwargs["dimensions"] = self._dim
        try:
            response = self._client.embeddings.create(**kwargs)
        except Exception as exc:  # pragma: no cover - 依赖外部服务
            raise EmbeddingError(f"向量化调用失败: {exc}") from exc

        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [[float(x) for x in item.embedding] for item in ordered]
        if len(vectors) != len(inputs):
            raise EmbeddingError(f"向量化返回条数不匹配：请求 {len(inputs)} 条，返回 {len(vectors)} 条")
        for vector in vectors:
            if len(vector) != self._dim:
                raise EmbeddingError(
                    f"向量维度不匹配：EMBEDDING_DIM={self._dim}，实际返回 {len(vector)} 维；"
                    "请检查 EMBEDDING_MODEL / EMBEDDING_DIM 配置"
                )
        return vectors
