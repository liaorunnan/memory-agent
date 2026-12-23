from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for path in (_ROOT / "src", _ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fakes import (  # noqa: E402
    FakeCoreStore,
    FakeEmbedder,
    FakeSummarizer,
    FakeVectorStore,
    FakeWorkingStore,
)

from memory_agent.memory_manager import MemoryManager  # noqa: E402


@pytest.fixture
def stack() -> SimpleNamespace:
    core = FakeCoreStore()
    working = FakeWorkingStore()
    vector = FakeVectorStore()
    embedder = FakeEmbedder(dim=32)
    summarizer = FakeSummarizer()
    manager = MemoryManager(
        core_store=core,
        working_store=working,
        vector_store=vector,
        embedder=embedder,
        summarizer=summarizer,
        recollection_window=5,
        summary_on_end=True,
    )
    manager.init_schema()
    return SimpleNamespace(
        core=core,
        working=working,
        vector=vector,
        embedder=embedder,
        summarizer=summarizer,
        manager=manager,
    )
