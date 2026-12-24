import sys
from types import SimpleNamespace

from echosight import index


def test_each_embedding_model_is_loaded_once(monkeypatch):
    loaded = []
    fake = SimpleNamespace(SentenceTransformer=lambda name, device: loaded.append(name) or object())
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.setattr(index, "quiet_model_loading", lambda: None)
    index.embedder.cache_clear()
    try:
        assert index.embedder("model-a") is index.embedder("model-a")
        index.embedder("model-b")
        assert loaded == ["model-a", "model-b"]
    finally:
        index.embedder.cache_clear()      # leave no fake model behind for other tests
